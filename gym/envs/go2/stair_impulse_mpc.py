"""Short-horizon fore-aft impulse planner for a straight staircase."""


def stair_impulse(x, speed, cruise_speed, staircase, goal_x, window_s, limit_bw_s):
    """Plan the first impulse using a bounded, constant-input horizon.

    Geometry sets a speed cap near a riser and a stopping target on the
    landing. The prediction models fore-aft momentum, not foot clearance.
    """
    start, tread, rise, count = staircase
    edges = [start + i * tread for i in range(count)]
    approach_speed = min(cruise_speed, max(0.12, 0.32 - 2.0 * rise))
    best_cost = float("inf")
    best_impulse = 0.0
    for fraction in range(-10, 11):
        impulse = limit_bw_s * fraction / 10
        position, velocity = x, speed
        cost = 0.02 * (impulse / limit_bw_s) ** 2
        for _ in range(4):
            next_velocity = velocity + 9.81 * impulse
            position += window_s * (velocity + next_velocity) / 2
            velocity = next_velocity
            target = min(cruise_speed, max(-0.15, 1.2 * (goal_x - position)))
            if any(-0.22 <= position - edge <= 0.20 for edge in edges):
                target = min(target, approach_speed)
            cost += (velocity - target) ** 2 + 4.0 * max(0.0, position - goal_x) ** 2
        if cost < best_cost:
            best_cost, best_impulse = cost, impulse
    return best_impulse
