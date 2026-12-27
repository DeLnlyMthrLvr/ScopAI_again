import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scopai import engine, mixed, people, ppo, think

PARAMS = ppo.init_params(jax.random.PRNGKey(3), 32)
CFG = ppo.Config(envs=8, width=32, mixed=True, epochs=1, minibatches=2)


def test_same_people_as_in_the_game():
    """The people of training and those of think.c choose with the same chances."""
    try:
        thinker = think.Thinker(PARAMS)
    except RuntimeError as error:
        pytest.skip(str(error))
    look = jax.jit(lambda s: (engine.observe(s, engine.current_seat(s)), engine.legal_actions(s)))
    chance = jax.jit(lambda o, l: jnp.exp(mixed.person_log_policy(PARAMS, jnp.array(people.WEIGHTS), o, l)))
    rng, step = np.random.default_rng(0), jax.jit(engine.step)
    for seed in range(4):
        state = engine.new_deal(jax.random.PRNGKey(seed), seed)
        hands, actions = np.asarray(state.where), []
        for _ in range(40):
            options, _, x = thinker.look(hands, seed, actions)
            np.testing.assert_allclose(np.asarray(chance(*look(state)))[options], people.chances(people.WEIGHTS, x), atol=2e-4)
            actions.append(int(rng.choice(options)))
            state = step(state, actions[-1])


def test_tables_and_people_are_drawn_as_planned():
    kinds = np.asarray(jax.vmap(mixed.draw_table)(jax.random.split(jax.random.PRNGKey(0), 4000)))
    assert (kinds == mixed.LEARNER).any(1).all()  # somebody always learns
    assert abs((kinds == mixed.LEARNER).all(1).mean() - 0.35) < 0.03
    for seat in range(4):
        assert abs((kinds[:, seat] == mixed.PERSON).mean() - (0.3 / 2 + 0.2 / 4 + 0.05 * 3 / 4)) < 0.03
    assert abs(sum(s for s, _ in mixed.TABLES.values()) - 1) < 1e-9
    alike = mixed.draw_people(jax.random.PRNGKey(1), mixed.others(PARAMS, spread=[0.0] * 13))
    np.testing.assert_allclose(alike, np.tile(people.WEIGHTS, (4, 1)), rtol=1e-5)
    assert np.std(mixed.draw_people(jax.random.PRNGKey(1), mixed.others(PARAMS)), 0).min() > 0


def test_only_the_network_in_training_teaches():
    others = mixed.others(PARAMS)
    params = ppo.init_params(jax.random.PRNGKey(4), 32, mixed=True)
    batch = jax.vmap(lambda k: ppo._rollout(params, k, engine.new_deal, CFG, others))(jax.random.split(jax.random.PRNGKey(5), 32))
    mine = np.asarray(batch.mine)
    assert set(np.unique(mine)) == {0.0, 1.0} and 0.5 < mine.mean() < 0.9
    assert batch.critic_in.shape[-1] == 289 + 8
    # Its own moves carry its own chances, the moves of others do not.
    flat = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), batch)
    logp = jax.vmap(lambda x, l, a: ppo._log_policy(params, x, l)[a])(flat.actor_in, flat.legal, flat.action)
    same = np.abs(np.asarray(logp - flat.logp)) < 1e-4
    assert same[mine.ravel() == 1].all() and not same[mine.ravel() == 0].all()
    # The moves of others do not reach the actor.
    changed = flat._replace(advantage=jnp.where(flat.mine > 0, flat.advantage, 99.0), logp=jnp.where(flat.mine > 0, flat.logp, -50.0))
    slopes = [jax.grad(ppo._loss, has_aux=True)(params, b, 0.01, 1.0, CFG)[0] for b in (flat, changed)]
    for a, b in zip(*(jax.tree.leaves({k: v for k, v in s.items() if k != "critic"}) for s in slopes)):
        np.testing.assert_allclose(a, b, atol=1e-5)


def test_continues_from_an_earlier_network():
    old = ppo.fresh_state(jax.random.PRNGKey(0), ppo.Config(width=32))
    cfg = CFG._replace(critic_first=2)
    start = ppo.continue_from(old, jax.random.PRNGKey(1), cfg)
    assert start.params["critic"][0]["w"].shape[0] == old.params["critic"][0]["w"].shape[0] + 8
    seen = []
    ppo.train(jax.random.PRNGKey(2), engine.new_deal, cfg, 3, lambda s, i: seen.append(s.params), 1, None, start, mixed.others(old.params))
    actor = [np.asarray(p["actor"][0]["w"]) for p in [old.params, *seen]]
    assert (actor[0] == actor[2]).all() and (actor[2] != actor[3]).any()  # first only the critic learns
    assert (np.asarray(seen[0]["critic"][0]["w"][:289]) != np.asarray(old.params["critic"][0]["w"])).any()
    with pytest.raises(ValueError):
        ppo.train(jax.random.PRNGKey(2), engine.new_deal, cfg, 1)


def test_measuring_is_fair():
    who = mixed.others(PARAMS)
    same, _ = mixed.measure(PARAMS, who, (mixed.LEARNER, mixed.RIVAL) * 2, 64)
    assert abs(same) < 1e-6  # the same network on both sides, every deal played both ways
    result = mixed.report(PARAMS, who, 64)
    assert set(result) == {f"eval/{k}{e}" for k in mixed.EXAMS for e in ("", "_se")}
