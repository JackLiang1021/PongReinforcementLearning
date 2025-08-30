import os

import numpy as np

class QLearningPaddleAgent:
    def __init__(
        self,

        err_bins=9, xdist_bins=6, angle_bins=5, ph_bins=3, ps_bins=3,

        alpha=0.15, gamma=0.99,
        epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995,
        seed=42,

        time_penalty=-0.0015,
        touch_reward=+2.5,
        miss_penalty=-6.0,
        score_reward=+15.0,
        delta_err_coeff=+0.05,
        dir_bonus=+0.02,
    ):
        self.rng = np.random.default_rng(seed)
        self.actions = (0, 1, 2)
        self.q = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.err_bins = err_bins
        self.xdist_bins = xdist_bins
        self.angle_bins = angle_bins
        self.ph_bins = ph_bins
        self.ps_bins = ps_bins


        self.time_penalty = time_penalty
        self.touch_reward = touch_reward
        self.miss_penalty = miss_penalty
        self.score_reward = score_reward
        self.delta_err_coeff = delta_err_coeff
        self.dir_bonus = dir_bonus

        self.total_steps = 0
        self.episode_idx = 0
        self._ep_return = 0.0
        self._ep_len = 0
        self.ep_hits = 0
        self.ep_approach_frames = 0
        self.total_points_won = 0
        self.total_points_lost = 0


        self._last_err = None


    @staticmethod
    def _reflect_y(y, H):
        period = 2.0 * H
        y_mod = y % period
        return y_mod if y_mod <= H else (period - y_mod)

    def _predict_intercept_y(self, ball, paddle, W, H):

        vx, vy = ball.velocity[0], ball.velocity[1]
        x_target = paddle.rect.right + ball.radius
        if vx >= -1e-6:
            return None
        dt = (x_target - ball.x) / vx
        y_no_wall = ball.y + vy * dt
        return self._reflect_y(y_no_wall, H)

    def _bin(self, val, lo, hi, bins):
        val = max(lo, min(hi, val))
        r = (val - lo) / (hi - lo + 1e-9)
        idx = int(r * bins)
        return min(bins - 1, max(0, idx))

    def _state(self, ball, paddle, W, H):
        vx, vy = ball.velocity[0], ball.velocity[1]
        to_left = 1 if vx < 0 else 0

        x_plane = paddle.rect.right + ball.radius
        xdist = max(0.0, (ball.x - x_plane) / W)  # 0..~1
        xdist_bin = self._bin(xdist, 0.0, 1.0, self.xdist_bins)

        intercept_y = self._predict_intercept_y(ball, paddle, W, H)
        if intercept_y is None:
            err_norm = 0.0
        else:
            err = (intercept_y - paddle.rect.centery) / (paddle.rect.height / 2.0)
            err = max(-2.0, min(2.0, err))
            err_norm = (err + 2.0) / 4.0
        err_bin = self._bin(err_norm, 0.0, 1.0, self.err_bins)

        angle = float(np.arctan2(abs(vy), abs(vx) + 1e-9))
        angle_norm = angle / (0.5 * np.pi)
        angle_bin = self._bin(angle_norm, 0.0, 1.0, self.angle_bins)


        ph = paddle.rect.height / float(H)
        ps = paddle.speed / float(getattr(ball, "speed", 12))
        ph_bin = self._bin(ph, 0.0, 0.3, self.ph_bins)
        ps_bin = self._bin(ps, 0.0, 2.0, self.ps_bins)

        return (to_left, err_bin, xdist_bin, angle_bin, ph_bin, ps_bin)

    def _ensure_state(self, s):
        if s not in self.q:
            self.q[s] = np.zeros(len(self.actions), dtype=np.float32)
        return self.q[s]

    def act(self, state, training=True):
        qvals = self._ensure_state(state)
        if training and (self.rng.random() < self.epsilon):
            return int(self.rng.integers(0, len(self.actions)))
        max_q = qvals.max()
        best = np.flatnonzero(qvals == max_q)
        return int(self.rng.choice(best))

    def learn(self, s, a, r, s_next, done):
        q_s = self._ensure_state(s)
        if done:
            target = r
        else:
            target = r + self.gamma * float(self._ensure_state(s_next).max())
        q_s[a] += self.alpha * (target - q_s[a])

    def reward(self, prev_vx, ball, paddle, W, H, action=None):
        self._ep_len += 1
        reward = self.time_penalty
        done = False

        vx, vy = ball.velocity[0], ball.velocity[1]
        approaching = vx < 0

        if approaching:
            self.ep_approach_frames += 1


        near_left = ball.x <= (paddle.rect.right + ball.radius + 2.0)
        if prev_vx < 0 and vx > 0 and near_left:
            reward += self.touch_reward
            self.ep_hits += 1

        intercept_y = self._predict_intercept_y(ball, paddle, W, H)
        err_now = None
        if approaching and (intercept_y is not None):
            err_now = (intercept_y - paddle.rect.centery) / (paddle.rect.height / 2.0)
            err_now = max(-2.0, min(2.0, err_now))
            if self._last_err is not None:
                reward += self.delta_err_coeff * (abs(self._last_err) - abs(err_now))
        self._last_err = err_now if approaching else None

        if approaching and (action is not None) and (err_now is not None):
            if   err_now >  0 and action == 1: reward += self.dir_bonus
            elif err_now <  0 and action == 0: reward += self.dir_bonus



        if ball.x + ball.radius < 0:
            reward += self.miss_penalty
            done = True
            self.total_points_lost += 1
        elif ball.x - ball.radius > W:
            reward += self.score_reward
            done = True
            self.total_points_won += 1

        self._ep_return += reward
        return reward, done

    def on_episode_end(self):
        total_pts = self.total_points_won + self.total_points_lost
        winrate = (self.total_points_won / total_pts) if total_pts > 0 else 0.0
        hitrate = (self.ep_hits / self.ep_approach_frames) if self.ep_approach_frames > 0 else 0.0
        print(f"[episode {self.episode_idx}] G={self._ep_return:+.3f} len={self._ep_len} "
              f"hits={self.ep_hits} appr_frames={self.ep_approach_frames} "
              f"hit_rate={hitrate:.2f} winrate_all={winrate:.2f} "
              f"eps={self.epsilon:.3f} qstates={len(self.q)}")
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.episode_idx += 1
        self._ep_return = 0.0
        self._ep_len = 0
        self.ep_hits = 0
        self.ep_approach_frames = 0
        self._last_err = None

    # ---------- debug ----------
    def debug_step(self, s, a, r, s_next, done, print_every=240):
        self.total_steps += 1
        if print_every and (self.total_steps % print_every == 0):
            q_s = self._ensure_state(s).copy()
            q_next = self._ensure_state(s_next).copy()
            print(f"[step {self.total_steps}] eps={self.epsilon:.3f} a={a} r={r:+.3f} "
                  f"Q(s)={np.round(q_s,3)} maxQ(s')={q_next.max():+.3f}")

    def debug_state_snapshot(self, ball, paddle, W, H):
        s = self._state(ball, paddle, W, H)
        q_s = self._ensure_state(s).copy()
        print(f"[snapshot] state={s}, Q={np.round(q_s,3)}, eps={self.epsilon:.3f}")

    def evaluate_greedy(self, env_step, points=20):
        old_eps = self.epsilon
        self.epsilon = 0.0
        wins = 0
        for _ in range(points):
            point_done = False
            while not point_done:
                point_done = env_step(training=False, learn=False)
            wins += 1 if getattr(env_step, "last_point_left_won", False) else 0
        self.epsilon = old_eps
        wr = wins / max(1, points)
        print(f"[eval] greedy winrate over {points} points: {wr:.2f}")
        return wr

    def save_q(self, path="q_table.npz"):
        items = list(self.q.items())
        if path.endswith(".npz"):
            if not items:
                np.savez(path,
                         keys=np.zeros((0, 6), dtype=np.int16),
                         vals=np.zeros((0, len(self.actions)), dtype=np.float32),
                         err_bins=self.err_bins, xdist_bins=self.xdist_bins,
                         angle_bins=self.angle_bins, ph_bins=self.ph_bins, ps_bins=self.ps_bins,
                         alpha=self.alpha, gamma=self.gamma, epsilon=self.epsilon,
                         episode_idx=self.episode_idx)
                return
            keys = np.asarray([k for k, _ in items], dtype=np.int16)
            vals = np.asarray([v for _, v in items], dtype=np.float32)
            np.savez(path, keys=keys, vals=vals,
                     err_bins=self.err_bins, xdist_bins=self.xdist_bins,
                     angle_bins=self.angle_bins, ph_bins=self.ph_bins, ps_bins=self.ps_bins,
                     alpha=self.alpha, gamma=self.gamma, epsilon=self.epsilon,
                     episode_idx=self.episode_idx)
        else:

            obj = np.empty(len(items), dtype=object)
            for i, (k, v) in enumerate(items):
                obj[i] = (k, v.astype(np.float32))
            np.save(path, obj, allow_pickle=True)

    def load_q(self, path="q_table.npz"):
        import os
        if not os.path.exists(path):
            print(f"[load] no saved Q-table at {os.path.abspath(path)}, starting fresh")
            self.q = {}
            return False

        if path.endswith(".npz"):
            data = np.load(path, allow_pickle=False)
            keys = data["keys"];
            vals = data["vals"]
            self.q = {tuple(int(x) for x in k.tolist()): v.astype(np.float32, copy=False)
                      for k, v in zip(keys, vals)}

            for name in ["err_bins", "xdist_bins", "angle_bins", "ph_bins", "ps_bins"]:
                if name in data and getattr(self, name) != int(data[name]):
                    print(f"[warn] {name} mismatch: saved={int(data[name])} current={getattr(self, name)}")
            if "epsilon" in data:
                self.epsilon = float(data["epsilon"])
            if "episode_idx" in data:
                self.episode_idx = int(data["episode_idx"])
        else:
            data = np.load(path, allow_pickle=True)
            self.q = {}
            for item in data:
                k, v = item
                self.q[tuple(k)] = np.asarray(v, dtype=np.float32)

        print(f"[load] restored Q-table with {len(self.q)} states from {os.path.abspath(path)}")
        return True
