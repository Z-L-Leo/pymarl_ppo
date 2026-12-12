import copy
from components.episode_buffer import EpisodeBatch
from modules.critics.ppo import PPOCritic
from utils.rl_utils import build_gae_targets
import torch as th
from torch.optim import RMSprop


class PPOLearner:
    def __init__(self, mac, scheme, logger, args):
        self.args = args
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.mac = mac
        self.logger = logger

        self.last_target_update_step = 0
        self.critic_training_steps = 0

        self.log_stats_t = -self.args.learner_log_interval - 1

        self.critic = PPOCritic(scheme, args)
        self.target_critic = copy.deepcopy(self.critic)

        self.agent_params = list(mac.parameters())
        self.critic_params = list(self.critic.parameters())
        self.params = self.agent_params + self.critic_params

        self.agent_optimiser = RMSprop(params=self.agent_params, lr=args.lr, alpha=args.optim_alpha, eps=args.optim_eps)
        self.critic_optimiser = RMSprop(params=self.critic_params, lr=args.critic_lr, alpha=args.optim_alpha, eps=args.optim_eps)

        self.gdi_tracker = None
        if getattr(self.args, "use_gdi_monitor", False):
            self.gdi_tracker = GDITrackerAndShaper(scheme, args, training_shaping=False)

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int):
        # Get the relevant quantities
        bs = batch.batch_size
        max_t = batch.max_seq_length
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"][:, :-1]

        critic_mask = mask.clone()
        mask = mask.repeat(1, 1, self.n_agents).reshape(-1)

        # Compute old policy log-probabilities before PPO update epochs
        old_pi, old_log_pi_taken = self._forward_policy(batch, actions, avail_actions, mask)
        old_log_pi_taken = old_log_pi_taken.detach()

        if self.gdi_tracker is not None:
            old_pi_bta = old_pi.detach().view(bs, max_t - 1, self.n_agents, self.n_actions)
            self.gdi_tracker.step(batch, old_pi_bta, critic_mask, t_env)

        advantages, critic_train_stats = self._train_critic(
            batch, rewards, terminated, avail_actions, critic_mask, bs, max_t
        )
        advantages = advantages.detach().reshape(-1)

        if getattr(self.args, "normalize_advantages", False):
            mask_sum = mask.sum()
            if mask_sum.item() > 1:
                adv_mean = (advantages * mask).sum() / mask_sum
                adv_var = (((advantages - adv_mean) * mask) ** 2).sum() / mask_sum
                advantages = (advantages - adv_mean) / (th.sqrt(adv_var) + 1e-8)

        ppo_epochs = getattr(self.args, "ppo_epochs", 4)
        eps_clip = getattr(self.args, "eps_clip", 0.2)
        entropy_coef = getattr(self.args, "entropy_coef", 0.0)

        ppo_loss = None
        grad_norm = None
        pi = old_pi

        for _ in range(ppo_epochs):
            pi, log_pi_taken = self._forward_policy(batch, actions, avail_actions, mask)

            ratios = th.exp(log_pi_taken - old_log_pi_taken)
            surr1 = ratios * advantages
            surr2 = th.clamp(ratios, 1.0 - eps_clip, 1.0 + eps_clip) * advantages

            policy_loss = -((th.min(surr1, surr2)) * mask).sum() / mask.sum()

            if entropy_coef > 0.0:
                log_pi = th.log(pi + 1e-10)
                entropy = -(pi * log_pi).sum(dim=-1)
                entropy_loss = (entropy * mask).sum() / mask.sum()
                ppo_loss = policy_loss - entropy_coef * entropy_loss
            else:
                ppo_loss = policy_loss

            # Optimise agents
            self.agent_optimiser.zero_grad()
            ppo_loss.backward()
            grad_norm = th.nn.utils.clip_grad_norm_(self.agent_params, self.args.grad_norm_clip)
            self.agent_optimiser.step()

        if (self.critic_training_steps - self.last_target_update_step) / self.args.target_update_interval >= 1.0:
            self._update_targets()
            self.last_target_update_step = self.critic_training_steps

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            ts_logged = len(critic_train_stats["critic_loss"])
            for key in ["critic_loss", "critic_grad_norm", "td_error_abs", "v_mean", "target_mean"]:
                self.logger.log_stat(key, sum(critic_train_stats[key]) / ts_logged, t_env)

            self.logger.log_stat("advantage_mean", (advantages * mask).sum().item() / mask.sum().item(), t_env)
            self.logger.log_stat("ppo_loss", ppo_loss.item(), t_env)
            self.logger.log_stat("agent_grad_norm", grad_norm, t_env)
            self.logger.log_stat("pi_max", (pi.max(dim=1)[0] * mask).sum().item() / mask.sum().item(), t_env)
            if self.gdi_tracker is not None:
                self.gdi_tracker.log_stats(self.logger, t_env)
            self.log_stats_t = t_env

    def _forward_policy(self, batch, actions, avail_actions, mask):
        mac_out = []
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length - 1):
            agent_outs = self.mac.forward(batch, t=t)
            mac_out.append(agent_outs)
        mac_out = th.stack(mac_out, dim=1)  # Concat over time

        # Mask out unavailable actions, renormalise (out-of-place for PyTorch 2.x autograd safety)
        mac_out = mac_out * avail_actions.float()
        mac_out = mac_out / (mac_out.sum(dim=-1, keepdim=True) + 1e-10)

        pi = mac_out.reshape(-1, self.n_actions)
        pi_taken = th.gather(pi, dim=1, index=actions.reshape(-1, 1)).squeeze(1)
        pi_taken = th.where(mask > 0, pi_taken, th.ones_like(pi_taken))
        log_pi_taken = th.log(pi_taken.clamp_min(1e-10))
        return pi, log_pi_taken

    def _train_critic(self, batch, rewards, terminated, avail_actions, mask, bs, max_t):
        # Compute target values and GAE targets
        with th.no_grad():
            target_vals = self.target_critic(batch).squeeze(3)
        gae_lambda = getattr(self.args, "gae_lambda", getattr(self.args, "td_lambda", 0.95))
        advantages, targets = build_gae_targets(
            rewards, terminated, mask, target_vals, self.args.gamma, gae_lambda
        )

        running_log = {
            "critic_loss": [],
            "critic_grad_norm": [],
            "td_error_abs": [],
            "target_mean": [],
            "v_mean": [],
        }

        for t in reversed(range(rewards.size(1))):
            mask_t = mask[:, t].expand(-1, self.n_agents)
            if mask_t.sum() == 0:
                continue

            v_t = self.critic(batch, t).squeeze(3).squeeze(1)
            targets_t = targets[:, t]

            td_error = (v_t - targets_t.detach())

            # 0-out the targets that came from padded data
            masked_td_error = td_error * mask_t

            # Normal L2 loss, take mean over actual data
            loss = (masked_td_error ** 2).sum() / mask_t.sum()
            self.critic_optimiser.zero_grad()
            loss.backward()
            grad_norm = th.nn.utils.clip_grad_norm_(self.critic_params, self.args.grad_norm_clip)
            self.critic_optimiser.step()
            self.critic_training_steps += 1

            running_log["critic_loss"].append(loss.item())
            running_log["critic_grad_norm"].append(grad_norm)
            mask_elems = mask_t.sum().item()
            running_log["td_error_abs"].append((masked_td_error.abs().sum().item() / mask_elems))
            running_log["v_mean"].append((v_t * mask_t).sum().item() / mask_elems)
            running_log["target_mean"].append((targets_t * mask_t).sum().item() / mask_elems)

        return advantages, running_log

    def _update_targets(self):
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.logger.console_logger.info("Updated target network")

    def cuda(self):
        self.mac.cuda()
        self.critic.cuda()
        self.target_critic.cuda()
        if self.gdi_tracker is not None:
            self.gdi_tracker.cuda()

    def save_models(self, path):
        self.mac.save_models(path)
        th.save(self.critic.state_dict(), "{}/critic.th".format(path))
        th.save(self.agent_optimiser.state_dict(), "{}/agent_opt.th".format(path))
        th.save(self.critic_optimiser.state_dict(), "{}/critic_opt.th".format(path))
        if self.gdi_tracker is not None:
            self.gdi_tracker.save_models(path)

    def load_models(self, path):
        self.mac.load_models(path)
        self.critic.load_state_dict(th.load("{}/critic.th".format(path), map_location=lambda storage, loc: storage))
        # Not quite right but I don't want to save target networks
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.agent_optimiser.load_state_dict(th.load("{}/agent_opt.th".format(path), map_location=lambda storage, loc: storage))
        self.critic_optimiser.load_state_dict(th.load("{}/critic_opt.th".format(path), map_location=lambda storage, loc: storage))
        if self.gdi_tracker is not None:
            self.gdi_tracker.load_models(path)
