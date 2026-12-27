"""PPO self-play. One network plays all four seats.

The actor sees only an Observation. The critic sees all four hands, is used
only while training, and predicts the final points of team 0 minus team 1.
"""
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import optax

from . import engine
from .actions import ACTION_CARD, ACTION_KIND, ACTION_SET, SET_MASK

_TAKES = jnp.asarray(SET_MASK, jnp.float32)
REWARD_SCALE = 5.0


class Config(NamedTuple):
    envs: int = 1024
    steps: int = 40  # moves per episode: 40 for a full deal, 8 for the last two tricks
    epochs: int = 4
    minibatches: int = 4
    width: int = 256
    lr: float = 1e-3
    clip: float = 0.2
    lam: float = 0.95
    entropy: float = 0.02  # falls linearly to entropy_end
    entropy_end: float = 0.002
    critic_first: int = 0  # updates in which only the critic learns, after --start-from
    mixed: bool = False  # play at tables with other kinds of players, see mixed.py


# --- network ----------------------------------------------------------------


def actor_features(obs: engine.Observation):
    steps = jnp.arange(40)
    seen = (steps < obs.t) & (obs.played >= 0)
    by_seat = jnp.zeros((4, 40)).at[obs.played_by, obs.played].max(seen.astype(jnp.float32))
    recent = obs.t - 1 - jnp.arange(4)  # the last trick, in order
    ok = (recent >= 0) & seen[recent]
    last = jax.nn.one_hot(obs.played[recent], 40) * ok[:, None]
    return jnp.concatenate(
        [
            obs.hand,
            obs.table,
            obs.captured.ravel(),
            obs.unseen,
            by_seat.ravel(),
            last.ravel(),
            obs.scopas / 5.0,
            jax.nn.one_hot(obs.last_capture, 2),
            jax.nn.one_hot(obs.t // 4, 10),
            jax.nn.one_hot(obs.t % 4, 4),
        ]
    ).astype(jnp.float32)


def critic_features(state: engine.State, kinds=None):
    """kinds: who sits where, for mixed tables (LEARNER = 0 needs no mark)."""
    who = [] if kinds is None else [kinds == 1, kinds == 2]
    return jnp.concatenate(
        [
            jax.nn.one_hot(state.where, 7).ravel(),
            jax.nn.one_hot(engine.current_seat(state), 4),
            jax.nn.one_hot(state.last_capture, 2),
            state.scopas / 5.0,
            state.t[None] / 40.0,
            *who,
        ]
    ).astype(jnp.float32)


def _dense(key, n_in, n_out, scale=1.0):
    return {"w": jax.nn.initializers.orthogonal(scale)(key, (n_in, n_out)), "b": jnp.zeros(n_out)}


def _mlp(layers, x):
    for i, layer in enumerate(layers):
        x = x @ layer["w"] + layer["b"]
        if i < len(layers) - 1:
            x = jax.nn.relu(x)
    return x


def init_params(key, width, mixed=False):
    state = engine.new_deal(jax.random.PRNGKey(0))
    n_actor = actor_features(engine.observe(state, 0)).shape[0]
    n_critic = critic_features(state, jnp.zeros(4, jnp.int32) if mixed else None).shape[0]
    k = jax.random.split(key, 9)
    init = jax.nn.initializers.normal(0.01)
    return {
        "actor": [_dense(k[0], n_actor, width, 2**0.5), _dense(k[1], width, width, 2**0.5), _dense(k[2], width, width)],
        "critic": [_dense(k[3], n_critic, width, 2**0.5), _dense(k[4], width, width, 2**0.5), _dense(k[5], width, 1)],
        # A move is described by its card, the cards it takes and its kind, so
        # what is learned about one move carries over to similar ones.
        "card": init(k[6], (40, width)),
        "takes": init(k[7], (40, width)),
        "kind": init(k[8], (4, width)),
    }


def log_policy(params, obs, legal):
    return _log_policy(params, actor_features(obs), legal)


def _log_policy(params, features, legal):
    h = _mlp(params["actor"], features)
    by_set = _TAKES @ (params["takes"] @ h)
    logits = (params["card"] @ h)[ACTION_CARD] + by_set[ACTION_SET] + (params["kind"] @ h)[ACTION_KIND]
    return jax.nn.log_softmax(jnp.where(legal, logits, -1e9))


# --- training ---------------------------------------------------------------


class Batch(NamedTuple):
    actor_in: jax.Array
    critic_in: jax.Array
    legal: jax.Array
    action: jax.Array
    logp: jax.Array
    advantage: jax.Array
    target: jax.Array
    mine: jax.Array  # 1 for moves of the network in training, 0 for those of others


def _rollout(params, key, start: Callable, cfg: Config, others=None):
    k0, k1 = jax.random.split(key)
    kinds = None
    if others is not None:
        from . import mixed

        k_table, k_people, k1 = jax.random.split(k1, 3)
        kinds, people = mixed.draw_table(k_table), mixed.draw_people(k_people, others)

    def turn(state, key):
        seat = engine.current_seat(state)
        legal = engine.legal_actions(state)
        obs = engine.observe(state, seat)
        actor_in, critic_in = actor_features(obs), critic_features(state, kinds)
        logp, mine = _log_policy(params, actor_in, legal), jnp.float32(1.0)
        if others is not None:
            mine = (kinds[seat] == mixed.LEARNER).astype(jnp.float32)
            logp = jnp.where(mine > 0, logp, mixed.other_log_policy(others, kinds[seat], people[seat], obs, legal))
        action = jax.random.categorical(key, logp)
        value = _mlp(params["critic"], critic_in)[0]
        sign = 1 - 2 * (seat % 2)
        return engine.step(state, action), (actor_in, critic_in, legal, action, logp[action], value, sign, mine)

    end, (actor_in, critic_in, legal, actions, logps, values, sign, mine) = jax.lax.scan(turn, start(k0), jax.random.split(k1, cfg.steps))
    total = engine.points(end).total
    final = (total[0] - total[1]) / REWARD_SCALE
    deltas = jnp.append(values[1:], final) - values

    def back(acc, d):
        acc = d + cfg.lam * acc
        return acc, acc

    _, gae = jax.lax.scan(back, 0.0, deltas, reverse=True)
    return Batch(actor_in, critic_in, legal, actions, logps, gae * sign, gae + values, mine)


def _loss(params, batch: Batch, entropy_weight, actor_on, cfg: Config):
    def one(actor_in, legal, action):
        logp = _log_policy(params, actor_in, legal)
        entropy = -jnp.sum(jnp.where(legal, jnp.exp(logp) * logp, 0.0))
        return logp[action], entropy

    logp, entropy = jax.vmap(one)(batch.actor_in, batch.legal, batch.action)
    value = _mlp(params["critic"], batch.critic_in)[:, 0]
    mine = batch.mine / jnp.maximum(batch.mine.sum(), 1.0)  # others do not teach the actor

    def mean(x):
        return (x * mine).sum()

    adv = batch.advantage / (jnp.sqrt(mean(jnp.square(batch.advantage - mean(batch.advantage)))) + 1e-8)
    ratio = jnp.exp(logp - batch.logp)
    gain = mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv))
    value_loss = jnp.square(value - batch.target).mean()
    info = {
        "entropy": mean(entropy),
        "value_loss": value_loss,
        "explained_variance": 1 - jnp.var(batch.target - value) / (jnp.var(batch.target) + 1e-8),
        "kl": mean(ratio - 1 - (logp - batch.logp)),  # how far the policy moved
        "clip_fraction": mean(jnp.abs(ratio - 1) > cfg.clip),
    }
    return 0.5 * value_loss - actor_on * (gain + entropy_weight * mean(entropy)), info


class TrainState(NamedTuple):
    """Everything needed to continue a run."""

    params: dict
    opt_state: tuple
    key: jax.Array
    update: int


def _optimizer():
    return optax.chain(optax.clip_by_global_norm(0.5), optax.scale_by_adam())


def fresh_state(key, cfg: Config):
    key, k = jax.random.split(key)
    params = init_params(k, cfg.width, cfg.mixed)
    return TrainState(params, _optimizer().init(params), key, 0)


def continue_from(state: TrainState, key, cfg: Config):
    """Start a new run from the network of an earlier one. If the critic had fewer
    inputs, the weights of the new ones start at zero."""

    def fit(old, new):
        old, extra = jnp.asarray(old), new.shape[0] - old.shape[0] if new.ndim else 0
        if extra < 0 or old.shape[1:] != new.shape[1:]:
            raise ValueError(f"cannot continue: shape {old.shape} does not fit {new.shape}")
        return jnp.concatenate([old, jnp.zeros((extra,) + old.shape[1:], old.dtype)]) if extra else old

    new = fresh_state(key, cfg)
    if state.params["actor"][0]["w"].shape != new.params["actor"][0]["w"].shape:
        raise ValueError("cannot continue: the actor has another size")
    params, opt_state = jax.tree.map(fit, (state.params, state.opt_state), (new.params, new.opt_state))
    return TrainState(params, opt_state, new.key, 0)


def train(key, start: Callable, cfg: Config, updates: int, callback=None, every=50, progress=None, resume=None, others=None):
    """Self-play training. start(key) returns the state an episode begins from.

    callback(state, info) runs every `every` updates and after the last one;
    info holds the training measures of that update. progress(update) gives the
    finished fraction of the run, which lowers the learning rate and entropy.
    It defaults to update / updates; pass a clock to train for a fixed time.
    Pass a TrainState as resume to continue an earlier run. others: the players that
    do not learn, for cfg.mixed (see mixed.others).
    """
    if cfg.mixed != (others is not None):
        raise ValueError("mixed tables need others, and only they do")
    progress = progress or (lambda update: update / updates)
    opt = _optimizer()
    state = fresh_state(key, cfg) if resume is None else resume

    @jax.jit
    def update(params, opt_state, key, done, actor_on, others):
        k_roll, k_perm = jax.random.split(key)
        keys = jax.random.split(k_roll, cfg.envs)
        batch = jax.vmap(lambda k: _rollout(params, k, start, cfg, others))(keys)
        batch = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), batch)
        weight = cfg.entropy + (cfg.entropy_end - cfg.entropy) * done
        lr = cfg.lr * (1 - 0.98 * done)
        n = cfg.envs * cfg.steps

        def minibatch(carry, idx):
            params, opt_state = carry
            part = jax.tree.map(lambda x: x[idx], batch)
            grads, info = jax.grad(_loss, has_aux=True)(params, part, weight, actor_on, cfg)
            info["grad_norm"] = optax.global_norm(grads)
            change, opt_state = opt.update(grads, opt_state)
            params = jax.tree.map(lambda p, c: p - lr * c, params, change)
            return (params, opt_state), info

        order = jax.vmap(lambda k: jax.random.permutation(k, n))(jax.random.split(k_perm, cfg.epochs))
        carry, info = jax.lax.scan(minibatch, (params, opt_state), order.reshape(cfg.epochs * cfg.minibatches, -1))
        return *carry, jax.tree.map(jnp.mean, info)

    done = progress(state.update)
    while state.update < updates and done < 1:
        key, k = jax.random.split(state.key)
        params, opt_state, info = update(state.params, state.opt_state, k, done, float(state.update >= cfg.critic_first), others)
        state = TrainState(params, opt_state, key, state.update + 1)
        done = progress(state.update)
        if callback and (state.update % every == 0 or state.update == updates or done >= 1):
            callback(state, info)
    return state.params


def make_player(params):
    def player(key, obs, legal):
        return jax.random.categorical(key, log_policy(params, obs, legal))

    return player
