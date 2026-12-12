import torch as th


def build_td_lambda_targets(rewards, terminated, mask, target_qs, n_agents, gamma, td_lambda):
    # Assumes  <target_qs > in B*T*A and <reward >, <terminated >, <mask > in (at least) B*T-1*1
    # Initialise  last  lambda -return  for  not  terminated  episodes
    ret = target_qs.new_zeros(*target_qs.shape)
    ret[:, -1] = target_qs[:, -1] * (1 - th.sum(terminated, dim=1))
    # Backwards  recursive  update  of the "forward  view"
    for t in range(ret.shape[1] - 2, -1,  -1):
        ret[:, t] = td_lambda * gamma * ret[:, t + 1] + mask[:, t] \
                    * (rewards[:, t] + (1 - td_lambda) * gamma * target_qs[:, t + 1] * (1 - terminated[:, t]))
    # Returns lambda-return from t=0 to t=T-1, i.e. in B*T-1*A
    return ret[:, 0:-1]


def build_gae_targets(rewards, terminated, mask, values, gamma, gae_lambda):
    # Assumes <values> in B*T*A (or B*T*1) and <rewards>, <terminated>, <mask> in (at least) B*(T-1)*1
    advantages = values.new_zeros(*values.shape)
    deltas = (rewards + gamma * values[:, 1:] * (1 - terminated) - values[:, :-1]) * mask
    # Backwards recursive update for Generalized Advantage Estimation (GAE)
    for t in range(values.shape[1] - 2, -1, -1):
        advantages[:, t] = deltas[:, t] + gamma * gae_lambda * (1 - terminated[:, t]) * mask[:, t] * advantages[:, t + 1]
    # Returns GAE advantages and value targets from t=0 to t=T-1, i.e. in B*(T-1)*A
    advantages = advantages[:, 0:-1]
    targets = (advantages + values[:, 0:-1]) * mask
    return advantages, targets


