import logging
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim

from tbtrl.evaluation import evaluate_policy
from tbtrl.losses import (
    CovarianceRegularizer,
    decision_mean,
    norm_penalty_loss_l1,
    norm_penalty_loss_l2,
    online_goal_separation_loss,
)
from tbtrl.models.goal_control import SIMPLE_SF_KINDS, GoalQControl
from tbtrl.random import set_seed
from tbtrl.replay import ReplayBuffer
from tbtrl.training.action_gap import advantage_target, validate_advantage_alpha
from tbtrl.training.common import (
    LossHistory,
    terminal_source_count,
    validate_training_options,
    validate_training_scalars,
)
from tbtrl.training.contrasts import PROBE_SIZE, discrete_contrasts
from tbtrl.training.results import DQNResult
from tbtrl.training.task_selection import KReplayOptions, TaskSelector

logger = logging.getLogger(__name__)

# Ma et al. (arXiv:2001.04025), Appendix F, constant-reward grid.
USF_SUCCESSOR_COEF = 0.01


def _relabel_and_discount(env, batch, goal, gamma, bootstrap_on_truncation):
    """Use the selected task's reward and termination for both Bellman equations."""
    rewards, terminated = env.relabel_transitions(batch, goal)
    done = terminated if bootstrap_on_truncation else (terminated + batch.truncated).clamp(0, 1)
    return rewards, gamma * (1.0 - done)


def usf_loss_terms(network, target, batch, goals, rewards, discounts, mask=None):
    """Scalar TD and vector SF errors (Ma et al., Eqs. 3–4), plus reward regression.

    The online transition features learn solely from observed reward. Treat them
    as fixed cumulants in the SF target. Both bootstraps use the same target
    policy action, including when the maximum scalar value has ties.
    """

    def take_action(vectors, actions):
        indices = actions.long().reshape(-1, 1, 1).expand(-1, 1, vectors.shape[-1])
        return vectors.gather(1, indices).squeeze(1)

    if rewards.shape != (len(batch.obs), 1) or discounts.shape != rewards.shape:
        raise ValueError("USF requires one reward and discount per transition, both shaped [B, 1].")
    w = network.encode_goal(goals)
    values, successors = network.action_values_and_successors(batch.obs, w)
    features = network.transition_features(batch.obs, batch.actions, batch.next_obs)
    with torch.no_grad():
        next_values, next_successors = target.action_values_and_successors(
            batch.next_obs, target.encode_goal(goals)
        )
        best, greedy = next_values.max(dim=1, keepdim=True)
        value_target = rewards + discounts * best
        sf_target = features.detach() + discounts * take_action(next_successors, greedy)
    q = values.gather(1, batch.actions.long().reshape(-1, 1))
    sf = take_action(successors, batch.actions)
    predicted_reward = (features * w).sum(dim=-1, keepdim=True)
    return (
        decision_mean((q - value_target).square(), mask),
        decision_mean((sf - sf_target).square().sum(dim=-1), mask),
        decision_mean((predicted_reward - rewards).square(), mask),
    )


def train_dqn(
    seed=42,
    q_network=None,
    q_target_network=None,
    env=None,
    buffer_capacity=None,
    lr_sa=0.001,
    lr_goal_init=0.001,
    obs_dim=None,
    device=None,
    total_steps=100000,
    warmup_steps=5000,
    batch_size=256,
    eval_freq=1000,
    gamma=0.99,
    tau=0.005,
    eps_start=1.0,
    eps_end=0.05,
    eps_decay_steps=50000,
    train_freq=4,
    goal=None,
    task_id=None,
    make_env=None,
    replay_task_buffers=None,
    task_goals=None,
    replay_ratio=0.5,
    replay_tasks_per_batch=None,
    replay_loss_coef=1.0,
    bootstrap_on_truncation=True,
    early_stop_reward=0.99,
    early_stop_patience=5,
    eval_episodes=8,
    enable_early_stop=True,
    sigreg_coef=0.001,
    sketch_dim=64,
    goal_separation_coef=0.001,
    goal_separation_target_cosine=0.85,
    psi_raw_norm_coef=0.0001,
    phi_raw_norm_coef=0.0001,
    current_buffer=None,
    k_replay=None,
    selector_state=None,
    advantage_alpha=0.0,
    admit_task=True,
    covariance_target_variance=1.0,
    independent_exploration=False,
):
    """
    Functional factorised critic:

        Q(s, a, g)
        =
        phi_theta(s, a)^T psi_eta(g)

    Replay rewards and goal termination are recomputed by env.relabel_transitions.

    A replay buffer may be shared across tasks. Each task is relabelled with
    its own goal from task_goals[task_id].

    No fixed targets are used or stored.

    Required replay batch fields:

        batch.obs
        batch.actions
        batch.rewards
        batch.next_obs
        batch.terminated
        batch.truncated

    Required network methods:

        q_network.encode_state_action(
            obs,
            action_onehot,
        )

        q_network.encode_goal(
            goal,
        )

        q_network.q_val_for_argmax_action_from_embedding(
            obs,
            task_embedding,
            normalize_embedding=False,
        )
    """
    validate_training_scalars(locals())
    if selector_state and k_replay is None:
        raise ValueError("Restoring selector_state requires k_replay.")
    if q_network is None:
        raise ValueError("q_network must be provided.")
    if q_target_network is None:
        raise ValueError("q_target_network must be provided.")
    if env is None:
        raise ValueError("env must be provided.")
    if buffer_capacity is None:
        raise ValueError("buffer_capacity must be provided.")
    if goal is None:
        raise ValueError("goal must be provided.")
    if task_id is None:
        raise ValueError("task_id must be provided.")
    if not isinstance(task_id, (int, np.integer)):
        raise TypeError("task_id must be an integer.")
    if make_env is None:
        raise ValueError("make_env must be provided.")
    if train_freq < 1:
        raise ValueError("train_freq must be >= 1.")
    validate_advantage_alpha(advantage_alpha)
    if device is None:
        device = next(q_network.parameters()).device
    device = torch.device(device)
    if obs_dim is None:
        obs_dim = int(env.observation_space.shape[0])
    validate_training_options(
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        buffer_capacity=buffer_capacity,
        batch_size=batch_size,
        eval_freq=eval_freq,
        train_freq=train_freq,
        tau=tau,
        gamma=gamma,
        replay_ratio=replay_ratio,
        replay_tasks_per_batch=replay_tasks_per_batch,
        early_stop_patience=early_stop_patience,
        eval_episodes=eval_episodes,
    )
    options = KReplayOptions.from_dict(k_replay) if k_replay is not None else None
    if options is not None and (replay_ratio != 0 or replay_tasks_per_batch is not None):
        raise ValueError(
            "k_replay owns replay budgets; set replay_ratio=0 and omit replay_tasks_per_batch."
        )
    if options is not None and current_buffer is None:
        raise ValueError("k_replay requires a current buffer from global replay.")
    selector = TaskSelector(options, selector_state) if options is not None else None
    if selector is not None and replay_task_buffers and not selector_state:
        raise ValueError("Existing k_replay archives require their selector_state.")
    replay_diagnostics = []
    first_update = True
    probe_inputs = None
    probe_reference = None
    soft_ball = not getattr(q_network, "uses_projection", True)
    control = isinstance(q_network, GoalQControl)
    if control and (
        options is None
        or options.selector != "random"
        or options.weighting != "uniform"
        or any(
            (
                sigreg_coef,
                goal_separation_coef,
                phi_raw_norm_coef,
                psi_raw_norm_coef,
                advantage_alpha,
            )
        )
    ):
        raise ValueError("DQN controls require random replay without TBTRL penalties.")
    if soft_ball and goal_separation_coef != 0:
        raise ValueError("Soft-ball DQN disables goal separation; set goal_separation_coef=0.")
    if type(independent_exploration) is not bool:
        raise ValueError("independent_exploration must be boolean")
    # New comparisons pair epsilon coins even when K changes the replay RNG stream.
    exploration = np.random.RandomState(seed) if independent_exploration else np.random
    set_seed(seed)
    env.action_space.seed(seed)
    sigreg_loss = CovarianceRegularizer(
        sketch_dim=sketch_dim, target_variance=covariance_target_variance
    )
    loss_history = LossHistory(eval_freq)
    if replay_task_buffers is None:
        replay_task_buffers = {}
    if task_goals is None:
        task_goals = {}
    if isinstance(goal, torch.Tensor):
        task_goals[task_id] = goal.detach().cpu().numpy().astype(np.float32, copy=True)
    else:
        task_goals[task_id] = np.asarray(goal, dtype=np.float32).copy()
    num_actions = env.action_space.n
    q_network = q_network.to(device)
    q_target_network = q_target_network.to(device)
    q_target_network.load_state_dict(q_network.state_dict())
    q_target_network.eval()
    for parameter in q_target_network.parameters():
        parameter.requires_grad_(False)
    goal_tensor = torch.as_tensor(
        np.asarray(goal, dtype=np.float32), dtype=torch.float32, device=device
    ).view(1, -1)
    opt_sa = optim.Adam(q_network.sa_encoder.parameters(), lr=lr_sa)
    opt_goal = optim.Adam(q_network.goal_encoder.parameters(), lr=lr_goal_init)
    buffer = current_buffer
    if buffer is None:
        buffer = ReplayBuffer(buffer_capacity, obs_dim, 1, device=device, discrete=True)
    elif (buffer.capacity, buffer.obs_dim, buffer.action_dim, buffer.discrete) != (
        buffer_capacity,
        obs_dim,
        1,
        True,
    ):
        raise ValueError("Current replay buffer does not match the DQN training specification.")

    def goal_batch_for(goal_value, batch_size, target_device):
        if isinstance(goal_value, torch.Tensor):
            goal_batch = goal_value.to(device=target_device, dtype=torch.float32)
        else:
            goal_batch = torch.as_tensor(
                np.asarray(goal_value, dtype=np.float32), dtype=torch.float32, device=target_device
            )
        if goal_batch.ndim == 1:
            goal_batch = goal_batch.unsqueeze(0)
        elif goal_batch.ndim != 2:
            raise ValueError(
                f"Goal must have shape [goal_dim] or [B, goal_dim]. Got {tuple(goal_batch.shape)}."
            )
        if goal_batch.shape[0] == 1:
            goal_batch = goal_batch.expand(batch_size, -1)
        elif goal_batch.shape[0] != batch_size:
            raise ValueError(
                f"Goal batch size does not match batch size: {goal_batch.shape[0]} vs {batch_size}."
            )
        return goal_batch

    def action_onehot_from_batch(batch):
        actions = batch.actions.long().view(-1)
        return F.one_hot(actions, num_classes=num_actions).to(dtype=batch.obs.dtype)

    def q_all_actions_from_goal(network, obs_t, goal_t):
        goal_batch = goal_batch_for(goal_t, obs_t.shape[0], obs_t.device)
        psi = network.encode_goal(goal_batch)
        return network.q_val_for_argmax_action_from_embedding(obs_t, psi, normalize_embedding=False)

    def moving_td_target(batch, batch_goal, rewards, discounts):
        next_obs = batch.next_obs
        next_goal_batch = goal_batch_for(batch_goal, next_obs.shape[0], next_obs.device)
        with torch.no_grad():
            next_q_values = q_all_actions_from_goal(q_target_network, next_obs, next_goal_batch)
            next_q = next_q_values.max(dim=-1, keepdim=True).values
            target = rewards + discounts * next_q
            if advantage_alpha > 0:
                current_values = q_all_actions_from_goal(
                    q_target_network, batch.obs, next_goal_batch
                )
                target = advantage_target(target, current_values, batch.actions, advantage_alpha)
        return target

    def factorised_q_from_batch(batch, batch_goal):
        action_onehot = action_onehot_from_batch(batch)
        goal_batch = goal_batch_for(batch_goal, batch.obs.shape[0], batch.obs.device)
        phi = q_network.encode_state_action(batch.obs, action_onehot)
        psi = q_network.encode_goal(goal_batch)
        return (phi * psi).sum(dim=-1, keepdim=True)

    def task_loss(batch, batch_goal):
        rewards, discounts = _relabel_and_discount(
            env, batch, batch_goal, gamma, bootstrap_on_truncation
        )
        mask_sources = getattr(env, "mask_terminal_sources", False)
        if control or mask_sources:
            goals = goal_batch_for(batch_goal, len(batch.obs), batch.obs.device)
        mask = env.decision_mask(batch.obs, goals) if mask_sources else None
        if control and q_network.kind == "usf":
            td, successor, reward = usf_loss_terms(
                q_network, q_target_network, batch, goals, rewards, discounts, mask
            )
            successor_losses.append(successor.detach())
            reward_losses.append(reward.detach())
            return td + USF_SUCCESSOR_COEF * successor + reward, td
        target = moving_td_target(batch, batch_goal, rewards, discounts)
        if control:
            scores = q_network.q_val_for_argmax_action(batch.obs, goals)
            q_values = scores.gather(1, batch.actions.long().view(-1, 1))
        else:
            q_values = factorised_q_from_batch(batch, batch_goal)
        if q_values.shape != target.shape:
            raise RuntimeError(
                f"Q-values and targets have different shapes: {q_values.shape} vs {target.shape}."
            )
        td = (
            F.mse_loss(q_values, target)
            if mask is None
            else decision_mean((q_values - target).square(), mask)
        )
        if control and q_network.kind in SIMPLE_SF_KINDS:
            estimate = q_network.reward_prediction(batch.next_obs, goals)
            reward = decision_mean((estimate - rewards).square(), mask)
            reward_losses.append(reward.detach())
            return td + reward, td
        return td, td

    def sigreg_phi_loss(batch):
        action_onehot = action_onehot_from_batch(batch)
        phi = q_network.encode_state_action(batch.obs, action_onehot)
        return sigreg_loss(phi)

    (obs, _) = env.reset(seed=seed)
    global_step = 0
    success_streak = 0
    start_time = time.perf_counter()
    eval_returns = []
    solved = False
    min_steps = None
    min_time = None
    cosine_matrix = None
    while global_step < total_steps:
        fraction = min(1.0, global_step / max(1, eps_decay_steps))
        epsilon = eps_start + fraction * (eps_end - eps_start)
        if exploration.random_sample() < epsilon:
            action = env.action_space.sample()
        else:
            obs_single = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                q_values = q_all_actions_from_goal(q_network, obs_single, goal_tensor)
            action = int(q_values.argmax(dim=-1).item())
        (next_obs, reward, terminated, truncated, _) = env.step(action)
        done = terminated or truncated
        buffer.add_transition(
            obs=obs,
            action=action,
            reward=reward,
            next_obs=next_obs,
            terminated=terminated,
            truncated=truncated,
        )
        obs = next_obs
        global_step += 1
        if done:
            (obs, _) = env.reset()
        if len(buffer) < warmup_steps or global_step % train_freq != 0:
            continue
        current_batch = buffer.sample(batch_size)
        update_started = time.perf_counter()
        selection_seconds = 0.0
        refresh = False
        geometry = {}
        if selector is not None:
            refresh = first_update or selector.updates % options.refresh_updates == 0
            if refresh:
                selection_started = time.perf_counter()
                candidates = [
                    i
                    for i in selector.candidate_ids
                    if i != task_id and i in replay_task_buffers and len(replay_task_buffers[i]) > 0
                ]
                if candidates:
                    with torch.no_grad():
                        descriptors = torch.as_tensor(
                            np.asarray([task_goals[i] for i in candidates]),
                            dtype=torch.float32,
                            device=device,
                        )
                        embeddings = q_network.encode_goal(descriptors)
                        vectors = embeddings.cpu().numpy()
                        profiles = vectors
                        if options.selector == "contrast":
                            profiles = (
                                discrete_contrasts(q_network, current_batch.obs, embeddings)
                                .cpu()
                                .numpy()
                            )
                    _, geometry = selector.select(dict(zip(candidates, profiles)))
                    geometry["contrast_state_actions"] = (
                        min(PROBE_SIZE, len(current_batch.obs)) * int(num_actions)
                        if options.selector == "contrast"
                        else 0
                    )
                else:
                    _, geometry = selector.select({})
                geometry["mean_value_drift"] = None if control else 0.0
                geometry["max_value_drift"] = None if control else 0.0
                if candidates and not control:
                    with torch.no_grad():
                        if probe_inputs is None:
                            source = replay_task_buffers[candidates[0]]
                            count = min(32, len(source))
                            probe_obs = torch.as_tensor(source.obs[:count], device=device)
                            probe_actions = (
                                torch.as_tensor(source.actions[:count], device=device)
                                .long()
                                .view(-1)
                            )
                            probe_onehot = F.one_hot(probe_actions, num_classes=num_actions).to(
                                probe_obs.dtype
                            )
                            probe_inputs = (probe_obs.clone(), probe_onehot)
                        phi_probe = q_network.encode_state_action(*probe_inputs).cpu().numpy()
                        values = phi_probe @ vectors.T
                        if probe_reference is None:
                            probe_reference = values.copy()
                        drift = np.abs(values - probe_reference)
                        geometry["mean_value_drift"] = float(drift.mean())
                        geometry["max_value_drift"] = float(drift.max())
                selection_seconds = time.perf_counter() - selection_started
            selected_old_task_ids = selector.selected
            replay_batches = [
                (i, task_goals[i], replay_task_buffers[i].sample(count))
                for i, count in zip(
                    selected_old_task_ids, selector.sample_counts(selected_old_task_ids)
                )
            ]
            regularised_goals = {i: task_goals[i] for i in selected_old_task_ids}
            regularised_goals[task_id] = task_goals[task_id]
        else:
            eligible_old_task_ids = []
            for old_task_id, old_buffer in replay_task_buffers.items():
                if old_buffer is None:
                    continue
                if len(old_buffer) < 1:
                    continue
                if old_task_id not in task_goals:
                    raise KeyError(
                        f"Missing goal for replay task {old_task_id}. Add it to task_goals."
                    )
                eligible_old_task_ids.append(old_task_id)
            replay_batches = []
            if len(eligible_old_task_ids) > 0 and replay_ratio > 0.0:
                if replay_tasks_per_batch is None:
                    n_old_tasks = len(eligible_old_task_ids)
                else:
                    n_old_tasks = min(int(replay_tasks_per_batch), len(eligible_old_task_ids))
                cycle_index = global_step // train_freq % len(eligible_old_task_ids)
                ordered_old_task_ids = (
                    eligible_old_task_ids[cycle_index:] + eligible_old_task_ids[:cycle_index]
                )
                selected_old_task_ids = ordered_old_task_ids[:n_old_tasks]
                replay_batch_size = max(1, int(batch_size * replay_ratio / n_old_tasks))
                for old_task_id in selected_old_task_ids:
                    old_buffer = replay_task_buffers[old_task_id]
                    if len(old_buffer) < replay_batch_size and current_buffer is None:
                        continue
                    old_batch = old_buffer.sample(replay_batch_size)
                    old_goal = task_goals[old_task_id]
                    replay_batches.append((old_task_id, old_goal, old_batch))
            regularised_goals = task_goals
        reward_losses = []
        successor_losses = []
        current_loss, current_td = task_loss(current_batch, goal)
        old_losses = []
        for old_task_id, old_goal, old_batch in replay_batches:
            old_loss, _ = task_loss(old_batch, old_goal)
            old_losses.append(old_loss)
        weighting_seconds = 0.0
        gradient_metrics = dict(
            weighting_gradient_passes=0, current_shared_grad_norm=None, replay_shared_grad_norms=[]
        )
        if selector is not None and old_losses and refresh:
            weighting_started = time.perf_counter()
            if options.weighting == "interference":
                parameters = tuple(q_network.sa_encoder[-1].parameters())

                def shared_gradient(loss):
                    gradients = torch.autograd.grad(loss, parameters, retain_graph=True)
                    return torch.cat([gradient.detach().flatten() for gradient in gradients])

                current_gradient = shared_gradient(current_loss)
                replay_gradients = [shared_gradient(loss) for loss in old_losses]
                selector.update_weights(current_gradient, replay_gradients)

                def finite_norm(gradient):
                    # Transfer before casting: MPS does not support float64.
                    norm = torch.linalg.vector_norm(gradient.cpu().to(dtype=torch.float64))
                    return float(norm) if torch.isfinite(norm) else None

                gradient_metrics = dict(
                    weighting_gradient_passes=1 + len(replay_gradients),
                    current_shared_grad_norm=finite_norm(current_gradient),
                    replay_shared_grad_norms=[finite_norm(g) for g in replay_gradients],
                )
                selector.gradient_passes += gradient_metrics["weighting_gradient_passes"]
            weighting_seconds = time.perf_counter() - weighting_started
        if len(old_losses) > 0:
            if selector is not None:
                weights = torch.as_tensor(selector.weights, device=device, dtype=current_loss.dtype)
                old_replay_loss = (torch.stack(old_losses) * weights).sum()
            else:
                old_replay_loss = torch.stack(old_losses).mean()
        else:
            old_replay_loss = torch.zeros((), device=device)
        if sigreg_coef > 0.0:
            current_sigreg = sigreg_phi_loss(current_batch)
        else:
            current_sigreg = torch.zeros((), device=device)
        if goal_separation_coef > 0.0 and len(regularised_goals) > 1:
            (goal_separation_loss, cosine_matrix) = online_goal_separation_loss(
                q_network=q_network,
                task_goals=regularised_goals,
                device=device,
                target_cosine=goal_separation_target_cosine,
            )
        else:
            goal_separation_loss = torch.zeros((), device=device)
        seen_task_ids = sorted(regularised_goals.keys())
        seen_goal_tensor = torch.as_tensor(
            np.asarray([regularised_goals[task_id] for task_id in seen_task_ids], dtype=np.float32),
            dtype=torch.float32,
            device=device,
        )
        if control:
            psi_raw_norm_loss = phi_raw_norm_loss = current_loss.new_zeros(())
            radius_metrics = {}
        else:
            raw_psi_all = q_network.goal_encoder(seen_goal_tensor)
            norm_penalty = norm_penalty_loss_l2 if soft_ball else norm_penalty_loss_l1
            psi_raw_norm_loss = norm_penalty(
                raw_psi_all,
                target_norm=q_network.psi_max_norm if soft_ball else q_network.psi_max_norm - 0.1,
            )
            actions = current_batch.actions.long().view(-1)
            action_onehot = F.one_hot(actions, num_classes=q_network.num_actions).to(
                dtype=current_batch.obs.dtype, device=current_batch.obs.device
            )
            sa_input = torch.cat([current_batch.obs, action_onehot], dim=-1)
            if soft_ball and replay_batches:
                sa_input = torch.cat(
                    [sa_input]
                    + [
                        torch.cat([batch.obs, action_onehot_from_batch(batch)], dim=-1)
                        for _, _, batch in replay_batches
                    ]
                )
            raw_phi_current = q_network.sa_encoder(sa_input)
            phi_raw_norm_loss = norm_penalty(
                raw_phi_current,
                target_norm=q_network.phi_max_norm if soft_ball else q_network.phi_max_norm - 0.1,
            )
            radius_metrics = {}
            if soft_ball:
                with torch.no_grad():
                    phi_norms = raw_phi_current.norm(dim=-1)
                    psi_norms = raw_psi_all.norm(dim=-1)
                    radius_metrics = dict(
                        phi_norm_samples=len(phi_norms),
                        phi_norm_mean=float(phi_norms.mean()),
                        phi_norm_max=float(phi_norms.max()),
                        psi_norm_mean=float(psi_norms.mean()),
                        psi_norm_max=float(psi_norms.max()),
                        phi_radius_excess_fraction=float(
                            (phi_norms > q_network.phi_max_norm).float().mean()
                        ),
                        psi_radius_excess_fraction=float(
                            (psi_norms > q_network.psi_max_norm).float().mean()
                        ),
                        phi_radius=q_network.phi_max_norm,
                        psi_radius=q_network.psi_max_norm,
                        norm_constraint="soft",
                        norm_penalty="squared_excess",
                    )
        total_loss = (
            current_loss
            + replay_loss_coef * old_replay_loss
            + sigreg_coef * current_sigreg
            + goal_separation_coef * goal_separation_loss
            + psi_raw_norm_coef * psi_raw_norm_loss
            + phi_raw_norm_coef * phi_raw_norm_loss
        )
        opt_sa.zero_grad(set_to_none=True)
        opt_goal.zero_grad(set_to_none=True)
        total_loss.backward()
        if lr_sa > 0.0:
            nn.utils.clip_grad_norm_(q_network.sa_encoder.parameters(), max_norm=10.0)
        if lr_goal_init > 0.0:
            nn.utils.clip_grad_norm_(q_network.goal_encoder.parameters(), max_norm=10.0)
        if lr_sa > 0.0:
            opt_sa.step()
        if lr_goal_init > 0.0:
            opt_goal.step()
        if control and q_network.kind == "slow-sf" and lr_sa > 0.0:
            q_network.consolidation.step(q_network.sa_encoder)
        bounded_metrics = {}
        gap_metrics = dict(
            advantage_alpha=advantage_alpha,
            gap_target_action_values=(
                int(num_actions)
                * (len(current_batch.obs) + sum(len(b.obs) for _, _, b in replay_batches))
                if advantage_alpha > 0
                else 0
            ),
        )
        if selector is not None:
            selector.updates += 1
            first_update = False
            bounded_metrics = dict(
                replay_samples=sum(len(batch.obs) for _, _, batch in replay_batches),
                regularised_goals=len(regularised_goals),
                selected_tasks=selector.selected.copy(),
                replay_weights=selector.weights.copy(),
                candidate_count=len(selector.candidate_ids),
                selector_seconds=selection_seconds,
                weighting_seconds=weighting_seconds,
                update_seconds=time.perf_counter() - update_started,
                optimiser_updates=selector.updates,
                weighting_gradient_passes_total=selector.gradient_passes,
                **gap_metrics,
                **gradient_metrics,
            )
            if refresh:
                replay_diagnostics.append(
                    dict(
                        step=global_step,
                        **bounded_metrics,
                        **terminal_source_count(env, ((g, b) for _, g, b in replay_batches)),
                        **geometry,
                        candidate_ids=selector.candidate_ids,
                        **radius_metrics,
                    )
                )
        loss_history.append(
            {
                "step": global_step,
                "epsilon": float(epsilon),
                "q_bound": None
                if soft_ball
                else float(q_network.phi_max_norm * q_network.psi_max_norm),
                "td": current_td.detach().item(),
                **(
                    {
                        "successor_td": successor_losses[0].item(),
                        "successor_coef": USF_SUCCESSOR_COEF,
                        "replay_successor_td": torch.stack(successor_losses[1:]).mean().item()
                        if old_losses
                        else 0.0,
                    }
                    if successor_losses
                    else {}
                ),
                **(
                    {
                        "reward_fit": reward_losses[0].item(),
                        "replay_reward_fit": torch.stack(reward_losses[1:]).mean().item()
                        if old_losses
                        else 0.0,
                    }
                    if reward_losses
                    else {}
                ),
                "replay": old_replay_loss.detach().item(),
                "sigreg": current_sigreg.detach().item(),
                "goal_separation": goal_separation_loss.detach().item(),
                "phi_norm": phi_raw_norm_loss.detach().item(),
                "psi_norm": psi_raw_norm_loss.detach().item(),
                "total": total_loss.detach().item(),
                "replay_tasks": len(replay_batches),
                **gap_metrics,
                **bounded_metrics,
                **radius_metrics,
            }
        )
        with torch.no_grad():
            for online_parameter, target_parameter in zip(
                q_network.parameters(), q_target_network.parameters()
            ):
                target_parameter.mul_(1.0 - tau).add_(tau * online_parameter)
        if global_step % eval_freq != 0:
            continue
        eval_env = make_env(goal=goal)

        def eval_policy(observation):
            observation_t = torch.as_tensor(
                observation, dtype=torch.float32, device=device
            ).unsqueeze(0)
            with torch.no_grad():
                q_values = q_all_actions_from_goal(q_network, observation_t, goal_tensor)
            return int(q_values.argmax(dim=-1).item())

        (mean_return, mean_length) = evaluate_policy(
            eval_env, eval_policy, episodes=eval_episodes, seed=seed + 100000 + global_step
        )
        eval_returns.append((global_step, mean_return))
        logger.info(
            "DQN task=%s step=%s return=%.3f length=%.1f losses=%s",
            task_id,
            global_step,
            mean_return,
            mean_length,
            loss_history[-1] if loss_history else {},
        )
        eval_env.close()
        if mean_return >= early_stop_reward:
            success_streak += 1
        else:
            success_streak = 0
        if success_streak >= early_stop_patience and not solved:
            solved = True
            min_steps = global_step
        if enable_early_stop and solved:
            logger.info(
                f"Early stopping at step={global_step}, return={mean_return:.3f}, streak={success_streak}"
            )
            break
    if min_steps is None:
        min_steps = global_step
    min_time = time.perf_counter() - start_time
    with torch.no_grad():
        final_task_embedding = q_network.encode_goal(goal_tensor).squeeze(0).detach().cpu().numpy()
    if selector is not None and admit_task:
        selector.observe_completed_task(task_id)
    return DQNResult(
        q_network,
        q_target_network,
        eval_returns,
        global_step,
        min_steps if solved else None,
        min_time,
        buffer,
        final_task_embedding,
        cosine_matrix,
        loss_history,
        selector_state=selector.state_dict() if selector is not None else {},
        replay_diagnostics=replay_diagnostics,
    )
