import pygame
import gameObjects.Ball
import gameObjects.Paddle
import numpy as np

from gameObjects.players.QLearningPaddleAgent import QLearningPaddleAgent

pygame.init()
screen = pygame.display.set_mode((1280, 720))
clock = pygame.time.Clock()
running = True
DOUBLE_WINDOW_MS = 1000
SPEED_STEP = 100
SPEED_MIN = 0
last_keydown = {pygame.K_9: -10_000, pygame.K_0: -10_000}

font = pygame.font.Font(None, 72)
hud_font = pygame.font.Font(None, 24)

ball = gameObjects.Ball.Ball(screen, 6)
W, H = screen.get_size()
PADDLE_W, PADDLE_H = 10, 80

left_paddle  = gameObjects.Paddle.Paddle(screen, 20,                 H//2 - PADDLE_H//2, PADDLE_W, PADDLE_H)
right_paddle = gameObjects.Paddle.Paddle(screen, W - (20 + PADDLE_W), H//2 - PADDLE_H//2, PADDLE_W, PADDLE_H)

left_paddle.deadzone = 10**9

agent = QLearningPaddleAgent(

    err_bins=12, xdist_bins=10, angle_bins=8, ph_bins=4, ps_bins=2,

    # learning
    alpha=0.15, gamma=0.99,
    epsilon=1.0, epsilon_min=0.15, epsilon_decay=0.998,
    seed=0,

    time_penalty=-0.0015,
    touch_reward=3.0,
    miss_penalty=-6.0,
    score_reward=10.0,
    delta_err_coeff=0.05,
    dir_bonus=0.03
)
agent.load_q("C:\\Users\\Jack\\PycharmProjects\\rlearning\\q_table.npy")

speed = 500
episodes = 0
TRAINING = False

left_score = 0
right_score = 0
last_reward = 0.0
if hasattr(ball, "reset"):
    ball.reset(direction=None)

def draw_center_net(surface, color=(80,80,80), dash_len=20, gap=15):
    x = surface.get_width() // 2
    y = 0
    while y < surface.get_height():
        pygame.draw.line(surface, color, (x, y), (x, y + dash_len), 2)
        y += dash_len + gap

def draw_hud(surface):
    total_pts = agent.total_points_won + agent.total_points_lost
    winrate = (agent.total_points_won / total_pts) if total_pts > 0 else 0.0
    lines = [
        f"ep={episodes}  eps={agent.epsilon:.3f}  winrate={winrate:.2f}",
        f"last_r={last_reward:+.3f}  qstates={len(agent.q)}  steps={agent.total_steps}",
        f"speed={speed}",
        "Keys: (T)oggle training, (S)ave Q, (L)oad Q"

    ]
    y = 4
    for line in lines:
        surf = hud_font.render(line, True, (200,200,200))
        surface.blit(surf, (8, y))
        y += surf.get_height() + 2

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_t:
                TRAINING = not TRAINING
                print(f"[toggle] TRAINING = {TRAINING}")

            elif event.key == pygame.K_s:
                agent.save_q("q_table.npy");
                print("[save] q_table.npy")

            elif event.key == pygame.K_l:
                try:
                    agent.load_q("q_table.npy");
                    print("[load] q_table.npy")
                except Exception as e:
                    print("[load error]", e)

            elif event.key == pygame.K_r:
                speed = 100
                print("Speed reset to 100")

            elif event.key == pygame.K_9:
                speed *= 2
                print("Speed doubled:", speed)

            elif event.key == pygame.K_0:
                speed = max(1, speed // 2)  # keep integer, avoid 0
                print("Speed halved:", speed)

    right_paddle.sety(ball.gety())


    state = agent._state(ball, left_paddle, W, H)
    action = agent.act(state, training=TRAINING)

    if action == 0:
        left_paddle.move_up()
    elif action == 1:
        left_paddle.move_down()


    prev_vx = ball.velocity[0]


    ball.paddleCollision([left_paddle, right_paddle])
    ball.update()
    right_paddle.update()

    reward, done = agent.reward(prev_vx, ball, left_paddle, W, H, action=action)
    last_reward = reward
    next_state = agent._state(ball, left_paddle, W, H)

    if TRAINING:
        agent.learn(state, action, reward, next_state, done)
        agent.debug_step(state, action, reward, next_state, done, print_every=240)

    if done:
        episodes += 1
        agent.on_episode_end()


    if ball.x + ball.radius < 0:
        right_score += 1
        ball.reset(direction="left")
    elif ball.x - ball.radius > W:
        left_score += 1
        ball.reset(direction="right")


    screen.fill("black")
    draw_center_net(screen)
    left_text  = font.render(str(left_score),  True, (200,200,200))
    right_text = font.render(str(right_score), True, (200,200,200))
    screen.blit(left_text,  (W//2 - 100 - left_text.get_width()//2,  20))
    screen.blit(right_text, (W//2 + 100 - right_text.get_width()//2, 20))
    left_paddle.draw()
    right_paddle.draw()
    ball.draw()
    draw_hud(screen)
    pygame.display.flip()

    clock.tick(speed)

pygame.quit()
