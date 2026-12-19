"""MorphPolicy: a permutation-equivariant, morphology-agnostic policy over the kinematic graph.

A SHARED MLP applied to every joint token from ``morph_graph`` — so a single parameter set drives a
3-DOF arm, an 8-DOF quadruped, or a 24-DOF spider (the token count varies; the per-token function does
not). This is the MetaMorph idea in its simplest permutation-equivariant form (Theme 1). NumPy forward
for CPU-first validation + black-box (CMA/ES) tuning; the learnable JAX/Flax transformer + PPO replace
the forward on the GPU box behind the SAME ``observe``/``apply`` interface.
"""

from __future__ import annotations


class MorphPolicy:
    """Per-token embed → ONE self-attention block (tokens coordinate) → per-token action head. Attention
    is permutation-equivariant and handles any token count, so one parameter set drives any morphology;
    the attention + positional feature let symmetric limbs break symmetry (phase a gait). Same forward
    on CPU (NumPy, here) and GPU (Flax, in ``scripts/mjx_morph_ppo``)."""

    # Exteroception: a fixed-width perception vector (a ring of n_rays=8 range sensors + a 2-slot
    # velocity command) fed through ONE extra global token. Fixed across morphologies so the perception
    # weights transfer like the rest of the policy (see [[perception-next-keystone]]).
    PERCEPT_DIM = 10                                          # 8 rangefinder distances + (vx_cmd, wz_cmd)
    LEGACY_FEATURE_DIM = 24                                   # morph-token schema v1: 11 static + 13 runtime
    DATASHEET_FEATURE_DIM = 27                                # schema v2: + limits low/high + torque capacity
    LEGACY_VELOCITY_FEATURE_DIM = 26                          # v1 base token + [vx_cmd, wz_cmd]
    DATASHEET_VELOCITY_FEATURE_DIM = 29                       # v2 base token + the same command suffix

    def __init__(self, feature_dim: int, hidden: int = 32, seed: int = 0, *,
                 film: bool = False, topo_bias: bool = False, topo_buckets: int = 8):
        import numpy as np

        self.feature_dim = feature_dim
        self.hidden = hidden
        self.percept_dim = self.PERCEPT_DIM
        # Phase-5 tokenizer upgrades, OPT-IN so default policies are byte-identical (and n_params unchanged):
        #   film  -> FiLM joint-attribute conditioning (2603.00182): (1+gamma)*e + beta from the obs datasheet
        #   topo_bias -> topology-aware attention bias theta_{d(i,j)} on kinematic hop distance
        # Both weights are ZERO-init, so even when ON-but-untrained the forward is identical to OFF; GPU/ES
        # training moves them. Extra weights are appended LAST + tracked in an instance order, so a default
        # policy's parameter vector + n_params are exactly as before (banked policies load unchanged).
        self.film = bool(film)
        self.topo_bias = bool(topo_bias)
        self.topo_buckets = int(topo_buckets)
        # Anti-collapse RECIPE deploy metadata, banked WITH the policy (see recipe_rollout_morph): a non-None
        # obs_mean marks this as a recipe (PD-to-default + obs-norm) policy, so the deploy/replay paths drive it
        # with the SAME control + normalization it was trained under (a torque-residual rollout would NOT walk it).
        self.obs_mean = None
        self.obs_std = None
        # ADAPTIVE GAINS flag, banked WITH the policy (see recipe_gains): when True, every deploy/replay path
        # derives per-joint Kp/Kd from the body's effective inertia instead of the scalar 32/1.5 — so the recipe
        # that was tuned on the reference quadruped also walks a humanoid/heavy/spider body (the "any robot" leg).
        self.adaptive_gains = False
        self.cpg = None                                       # trot-CPG prior params (set when CPG-trained; see CPG_DEFAULT)
        self.decimation = 1                                   # control decimation (plan v2 T1.1): deploy hold-D-steps
        self.action_lpf = 0.0                                 # action EMA low-pass (plan v2 T1.2); 0 = off
        self.sphere_feet = False                              # sphere feet + feet-only collision (plan v2 T1.4); off = untouched
        self.phase_obs = False                                # P1 phase-clock obs (meta[9]): deploy feeds the gait clock
        #   [sin,cos] via the percept token (slots 8-9) so a clocked policy TIMES its steps; off = perception-blind
        self.command_conditioned = False                      # WS8/P6 (meta[10]): deploy feeds a [vx,wz] velocity
        #   command via the percept token (slots 8-9) so the policy TRACKS a commanded speed (L6); off = unconditioned
        # RECIPE-CONTROLLER marker (meta[11]): an EXPLICIT "this policy was trained under the recipe controller"
        # claim, so the deploy router stops INFERRING it from the incidental presence of obs_mean/cpg. Tri-state:
        # True = marked recipe; None = UNMARKED (a fresh in-memory policy, or an artifact saved before the slot
        # existed) -> rollout_deployed_morph_policy falls back to the legacy obs_mean/cpg inference. There is
        # deliberately no False: a 0.0 in the file means "unmarked", never "explicitly residual" (see from_npz).
        self.recipe_control = None
        rng = np.random.default_rng(seed)
        s = 0.3
        # NOTE: Wrange/brange are appended LAST so the rng draw order for We/Wq/Wk/Wv/Wo/Wh is unchanged
        # — a fresh policy's proprioceptive weights are bit-identical to before perception existed.
        self._arrs = {
            "We": rng.normal(0, s, (feature_dim, hidden)), "be": np.zeros(hidden),
            "Wq": rng.normal(0, s, (hidden, hidden)), "Wk": rng.normal(0, s, (hidden, hidden)),
            "Wv": rng.normal(0, s, (hidden, hidden)), "Wo": rng.normal(0, s, (hidden, hidden)),
            "Wh": rng.normal(0, s, (hidden, 1)), "bh": np.zeros(1),
            # Perception encoder: maps the percept vector straight into HIDDEN space (not feature_dim),
            # so the global perception token enters the attention block WITHOUT widening per-token obs.
            "Wrange": rng.normal(0, s, (self.PERCEPT_DIM, hidden)), "brange": np.zeros(hidden),
        }
        # Instance parameter order = base order (+ opt-in weights, appended last, zero-init = identity when off).
        self._order = list(self._ORDER)
        if self.film:
            self._arrs["Wfilm"] = np.zeros((feature_dim, 2 * hidden))   # -> (gamma, beta) per joint token
            self._order.append("Wfilm")
        if self.topo_bias:
            self._arrs["Wtopo"] = np.zeros(self.topo_buckets + 1)       # learned bias per hop distance 0..buckets
            self._order.append("Wtopo")

    def act(self, obs, ranges=None, cmd=None, hop=None):
        """(n_tokens, feature_dim) -> (n_tokens,) actions in [-1, 1].

        With ``ranges`` (a length-``n_rays`` distance vector) and optional ``cmd`` ([vx, wz] goal-velocity
        bias), a single GLOBAL perception token is appended and mixed through the SAME attention block, so
        the body can act on what it SENSES. ``ranges=None`` is byte-identical to the proprioception-only
        forward (perception-blind), so locomotion and every banked policy behave exactly as before.

        ``hop`` (an ``n_tokens x n_tokens`` kinematic hop-distance matrix, from ``topo_pe.hop_distance_matrix``)
        adds the topology-aware attention bias when this policy was built with ``topo_bias`` — else ignored.
        Both Phase-5 upgrades (FiLM, topo-bias) are identity when their weights are zero, so an off / untrained
        policy is byte-identical to before."""
        import numpy as np

        obs = self.adapt_observation(obs)
        if obs.shape[0] == 0:
            return np.zeros(0)
        a = self._arrs
        e = np.tanh(obs @ a["We"] + a["be"])                 # (N, H) per-token embedding
        if self.film and "Wfilm" in a:                       # FiLM: modulate each token by its own datasheet
            gb = obs @ a["Wfilm"]                            # (N, 2H) -> (gamma, beta); zero-init -> identity
            e = (1.0 + gb[:, :self.hidden]) * e + gb[:, self.hidden:]
        if ranges is not None:
            r = np.asarray(ranges, dtype=float).ravel()
            c = np.asarray(cmd if cmd is not None else [0.0, 0.0], dtype=float).ravel()
            percept = np.concatenate([r, c])
            percept = (percept[: self.percept_dim] if percept.size >= self.percept_dim
                       else np.concatenate([percept, np.zeros(self.percept_dim - percept.size)]))
            pt = np.tanh(percept @ a["Wrange"] + a["brange"])  # (H,) global perception token in hidden space
            e = np.vstack([e, pt[None, :]])                    # (N+1, H): joints + one perception token
        q, k, v = e @ a["Wq"], e @ a["Wk"], e @ a["Wv"]      # (N(+1), H)
        scores = (q @ k.T) / np.sqrt(self.hidden)            # (N(+1), N(+1))
        if self.topo_bias and hop is not None and "Wtopo" in a:   # structure-aware attention bias theta_{d(i,j)}
            nj = obs.shape[0]
            hop = np.asarray(hop)
            if hop.shape == (nj, nj):
                tb = a["Wtopo"]
                scores[:nj, :nj] += tb[np.clip(hop.astype(int), 0, len(tb) - 1)]   # zero-init -> no change
        scores -= scores.max(axis=1, keepdims=True)
        att = np.exp(scores); att /= att.sum(axis=1, keepdims=True)
        z = (att @ v) @ a["Wo"]                              # cross-token mixing (joints attend to perception)
        u = np.tanh(e + z)                                   # residual
        out = np.tanh(u @ a["Wh"] + a["bh"])                 # (N(+1), 1)
        return out[: obs.shape[0], 0]                        # drop the perception token's action

    def accepts_feature_dim(self, observed_dim: int) -> bool:
        """Whether an observation schema can be losslessly adapted for this policy.

        V2 only appends physical datasheet meaning to the old token schema. A v1
        policy can therefore ignore those three new columns and run exactly as it
        did when banked; arbitrary dimension mismatches remain rejected.
        """
        observed_dim = int(observed_dim)
        compatible_pairs = {
            (self.LEGACY_FEATURE_DIM, self.DATASHEET_FEATURE_DIM),
            (self.LEGACY_VELOCITY_FEATURE_DIM, self.DATASHEET_VELOCITY_FEATURE_DIM),
        }
        return (observed_dim == self.feature_dim
                or tuple(sorted((observed_dim, self.feature_dim))) in compatible_pairs)

    def adapt_observation(self, obs):
        """Translate between morph-token schemas v1 and v2 without shifting runtime fields."""
        import numpy as np

        obs = np.asarray(obs, dtype=float)
        if obs.ndim != 2:
            raise ValueError(f"morph observation must be rank 2, got shape {obs.shape}")
        observed = int(obs.shape[1])
        if observed == self.feature_dim:
            return obs
        legacy_to_v2 = {
            self.LEGACY_FEATURE_DIM: self.DATASHEET_FEATURE_DIM,
            self.LEGACY_VELOCITY_FEATURE_DIM: self.DATASHEET_VELOCITY_FEATURE_DIM,
        }
        if legacy_to_v2.get(self.feature_dim) == observed:
            return np.concatenate([obs[:, :11], obs[:, 14:]], axis=1)
        if legacy_to_v2.get(observed) == self.feature_dim:
            return np.concatenate([obs[:, :11], np.zeros((obs.shape[0], 3)), obs[:, 11:]], axis=1)
        raise ValueError(f"policy feature_dim {self.feature_dim} is incompatible with observation {observed}")

    # flat parameter vector — for black-box optimization (ES) on CPU before MJX/PPO
    _ORDER = ("We", "be", "Wq", "Wk", "Wv", "Wo", "Wh", "bh", "Wrange", "brange")

    def get_params(self):
        import numpy as np
        return np.concatenate([self._arrs[k].ravel() for k in self._order])

    def set_params(self, flat):
        import numpy as np
        flat = np.asarray(flat, dtype=float)
        i = 0
        for kk in self._order:
            arr = self._arrs[kk]; n = arr.size
            arr[...] = flat[i:i + n].reshape(arr.shape); i += n

    @property
    def n_params(self) -> int:
        return sum(a.size for a in self._arrs.values())

    @classmethod
    def from_npz(cls, path):
        """Load a policy trained on the GPU (``mjx_morph_attention.py --save``) into a CPU MorphPolicy.
        The attention arch matches exactly, so the SAME weights apply to ANY body (cross-morphology
        transfer) — load once, evaluate on a quadruped, a hexapod, a spider, etc."""
        import numpy as np

        d = np.load(path)
        feature_dim, hidden = int(d["meta"][0]), int(d["meta"][1])
        # Phase-5 opt-in weights are detected by key presence (same philosophy as Wrange): a policy trained
        # with FiLM / topo-bias carries "Wfilm" / "Wtopo"; older npz have neither -> the plain policy.
        buckets = int(len(d["Wtopo"]) - 1) if "Wtopo" in d.files else 8
        p = cls(feature_dim, hidden=hidden, film=("Wfilm" in d.files),
                topo_bias=("Wtopo" in d.files), topo_buckets=buckets)
        # Load only keys present in the file: pre-perception npz (8 keys, no Wrange/brange) load fine and
        # run perception-blind (the seeded Wrange/brange are never read unless act() is given ranges).
        for k in p._order:
            if k in d.files:
                arr = np.asarray(d[k], dtype=float)
                if p._arrs[k].shape == arr.shape:
                    p._arrs[k][...] = arr
                else:
                    p._arrs[k] = arr                          # adopt the saved shape (e.g. a different topo_buckets)
        # RECIPE policies bank their obs normalizer alongside the weights (older npz files have neither key ->
        # obs_mean stays None -> they deploy on the legacy residual path exactly as before).
        p.obs_mean = np.asarray(d["obs_mean"], dtype=float) if "obs_mean" in d.files else None
        p.obs_std = np.asarray(d["obs_std"], dtype=float) if "obs_std" in d.files else None
        # ADAPTIVE-GAINS flag rides in meta[4] (older 4-element meta -> stays False -> scalar 32/1.5 path).
        meta = d["meta"]
        p.adaptive_gains = bool(float(meta[4]) > 0.5) if len(meta) > 4 else False
        # TROT-CPG flag rides in meta[5]: a CPG-trained residual MUST deploy under the same CPG prior (else the
        # learned residual drives a body with no stepping rhythm). Older 5-element meta -> None -> scalar recipe.
        p.cpg = CPG_DEFAULT if (len(meta) > 5 and float(meta[5]) > 0.5) else None
        if "cpg_arr" in d.files:                             # EXACT banked CPG (per-body calf_phase/freq) -> deploy==train
            c = np.asarray(d["cpg_arr"], dtype=float)
            p.cpg = {"freq": float(c[0]), "thigh_amp": float(c[1]), "calf_amp": float(c[2]),
                     "calf_phase": float(c[3]), "residual_scale": float(c[4]), "leg_flip": bool(c[5] > 0.5)}
        # CONTROL DECIMATION rides in meta[6] (plan v2 T1.1): a policy trained at 50 Hz (D=10) MUST deploy at the
        # same rate or the gait mismatches. Older <=6-element meta -> 1 (every-step, unchanged). recipe_rollout_morph
        # and verify_submission read policy.decimation so deploy==train automatically.
        p.decimation = int(float(meta[6])) if len(meta) > 6 else 1
        p.action_lpf = float(meta[7]) if len(meta) > 7 else 0.0   # meta[7]: action EMA low-pass (T1.2); deploy==train
        p.sphere_feet = bool(float(meta[8]) > 0.5) if len(meta) > 8 else False  # meta[8]: sphere feet (T1.4); deploy==train
        p.phase_obs = bool(float(meta[9]) > 0.5) if len(meta) > 9 else False  # meta[9]: P1 phase-clock obs; deploy==train
        p.command_conditioned = bool(float(meta[10]) > 0.5) if len(meta) > 10 else False  # meta[10]: WS8/P6 vel-command
        # RECIPE-CONTROLLER marker rides in meta[11]. The GPU trainer's ONLY control law is the recipe (PD-to-default
        # + terminate-on-fall), but a run WITHOUT --cpg banks neither obs_mean nor cpg, so the deploy router used to
        # infer "not a recipe policy" and drove it under the LEGACY torque-residual rollout it was never trained with
        # — which also never terminates on a fall and drops the artifact's own meta[6]/meta[8]. Every biped, humanoid
        # and non-legged GPU run hit it, because gpu_trainer.default_training_recipe only sets cpg for >=3 legs.
        # UNMARKED (<=11-element meta, or a 0.0) stays None, NOT False: checkpoints already on disk cannot be
        # retro-marked, and to_npz stamps 0.0 for a policy of unknown provenance — so a 0.0 is an ABSENCE of evidence,
        # never a positive "residual" claim. rollout_deployed_morph_policy turns None back into the exact obs_mean/cpg
        # inference it used before, so every pre-marker artifact routes EXACTLY as it does today.
        p.recipe_control = True if (len(meta) > 11 and float(meta[11]) > 0.5) else None
        return p

    def to_npz(self, path, score: float = 0.0, *, normalizer=None):
        """Save this policy so it can be banked in the flywheel and reloaded (same format as from_npz). Pass
        ``normalizer=(mean, std)`` for a RECIPE policy so its obs normalizer is banked WITH the weights (the
        deploy/replay path then drives it under the same PD-to-default control + normalization it learned)."""
        import numpy as np
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        norm = normalizer
        if norm is None and getattr(self, "obs_mean", None) is not None:
            norm = (self.obs_mean, self.obs_std)              # fall back to the policy's own banked normalizer
        extra, recipe_flag = {}, 0.0
        if norm is not None:
            extra = {"obs_mean": np.asarray(norm[0], dtype=float), "obs_std": np.asarray(norm[1], dtype=float)}
            recipe_flag = 1.0
        # meta[11]: the EXPLICIT recipe-controller marker. 1.0 when this policy is KNOWN to be a recipe policy —
        # it was loaded from a marked artifact (``recipe_control``), or it banks an obs normalizer, which only a
        # recipe-trained policy has. 0.0 means UNMARKED, never "residual": an in-memory policy of unknown
        # provenance must keep falling back to the legacy inference in rollout_deployed_morph_policy, which is
        # what preserves today's behaviour for everything that isn't positively marked.
        recipe_marker = 1.0 if (recipe_flag or getattr(self, "recipe_control", None)) else 0.0
        np.savez(path, **{k: self._arrs[k] for k in self._order}, **extra,
                 meta=np.asarray([float(self.feature_dim), float(self.hidden), recipe_flag, float(score),
                                  1.0 if getattr(self, "adaptive_gains", False) else 0.0,
                                  1.0 if getattr(self, "cpg", None) else 0.0,
                                  float(getattr(self, "decimation", 1) or 1),      # meta[6]: control decimation
                                  float(getattr(self, "action_lpf", 0.0) or 0.0),     # meta[7]: action LPF
                                  1.0 if getattr(self, "sphere_feet", False) else 0.0,   # meta[8]: sphere feet (T1.4)
                                  1.0 if getattr(self, "phase_obs", False) else 0.0,    # meta[9]: P1 phase-clock obs
                                  1.0 if getattr(self, "command_conditioned", False) else 0.0,  # meta[10]: WS8/P6 cmd
                                  recipe_marker]))               # meta[11]: recipe controller (0.0 = UNMARKED)
        return str(path)


_STANDING_SPAWN_CACHE: dict = {}


def _standing_spawn_for(gene):
    """Free-base bodies must spawn STANDING ON THEIR FEET, not at the legacy fixed 0.1 m — that height puts a
    quadruped's feet ~0.15 m UNDER the floor, so the contact solver violently EJECTS it (base launches to ~7x
    standing height) and it can never find a gait. ``learn_locomotion`` already trains on a standing-spawn body,
    but every gene-based EVAL/skill path (``rollout_morph``, ``locomotion_episode``, batched scoring, the Gym
    env) compiled at 0.1 — so the policy was TRAINED on a standing body and DEPLOYED on a penetrating one (a
    +2.4 m swing in 2400-step travel, the difference between walking forward and bouncing backward). Centralise
    the standing height here so every path uses the SAME body as training. Cached per body (the settling probe
    is otherwise re-run on every rollout); fixed-base bodies (arms) are unaffected (spawn_z stays None)."""
    if getattr(gene, "base_mount", None) != "free":
        return None
    try:
        import json
        key = hash(json.dumps(gene.to_dict(), sort_keys=True, default=str))
    except Exception:  # noqa: BLE001 - fall back to identity if the gene isn't serialisable
        key = id(gene)
    z = _STANDING_SPAWN_CACHE.get(key)
    if z is None:
        from virturoid.services.gene_compiler import standing_spawn_z
        z = standing_spawn_z(gene, meshed=False)
        _STANDING_SPAWN_CACHE[key] = z
    return z


def robot_mjcf(robot) -> str:
    """Resolve a 'robot' to an MJCF string — either a composed RobotGene or a raw MJCF/URDF-derived XML
    string (an IMPORTED model). Lets the whole learn/evaluate pipeline work on bodies we DIDN'T compose.
    Free-base genes spawn STANDING (``standing_spawn_z``) so eval/deploy matches how they were trained."""
    if isinstance(robot, str):
        return robot
    from virturoid.services.gene_compiler import compile_gene_to_mjcf
    return compile_gene_to_mjcf(robot, spawn_z=_standing_spawn_for(robot))


# --- compiled-model cache -------------------------------------------------------------------------------
# Profiling the ES loop showed XML->MjModel compile (~13 ms) was ~25% of every rollout's wall-clock, and
# the SAME body is recompiled on every candidate evaluation (pop x generations times) — pure waste. The XML
# string fully determines MjModel, MjModel is READ-ONLY during stepping (all per-rollout state lives in
# MjData), so one compiled model is safely reused across every rollout of that body in this process. This
# is process-local (each multiprocessing worker keeps its own), so it composes with the parallel path; the
# result is bit-identical (deterministic compile), it's just ~25% less work. See the batched-rollout study.
from functools import lru_cache  # noqa: E402


@lru_cache(maxsize=32)
def _compiled_model_cached(xml: str, solver_iterations: int | None):
    import mujoco
    model = mujoco.MjModel.from_xml_string(xml)
    if solver_iterations is not None:
        model.opt.iterations = int(solver_iterations)
    return model


def compiled_model(xml: str, *, solver_iterations: int | None = None):
    """Compile (or reuse) an MjModel for ``xml``. Reused across rollouts of the same body — MjModel is
    read-only during stepping, so sharing it is safe and bit-identical, just far cheaper than recompiling.

    Solver settings are part of the cache key. Callers must request them at compile time instead of mutating a
    cached model after retrieval, which keeps one rollout's numerical configuration from leaking into another.
    """
    return _compiled_model_cached(xml, solver_iterations)


def rollout_morph(gene, policy: MorphPolicy | None = None, *, steps: int = 600, alpha: float = 0.6,
                  seed: int = 0, with_ranges: bool = False, n_rays: int = 8, max_range: float = 3.0) -> dict:
    """Drive ``gene`` (a composed RobotGene OR a raw MJCF string for an imported model) for ``steps`` with
    a MorphPolicy via the morph-graph interface, as a bounded residual on gravity comp. Returns stability +
    locomotion stats. CPU MuJoCo. The SAME policy object drives any morphology (obs/action dims are fixed).

    ``with_ranges`` compiles a rangefinder ring on the body and feeds sensed distances to the policy's
    perception token each step (exteroception); the default (False) is the proprioception-only rollout,
    byte-identical to before."""
    import mujoco
    import numpy as np

    from virturoid.services.morph_graph import encode_robot

    if with_ranges and not isinstance(gene, str):
        from virturoid.services.exteroception import read_ranges, with_rangefinders
        model = compiled_model(with_rangefinders(gene, walls=None, n_rays=n_rays), solver_iterations=20)
    else:
        with_ranges = False                                  # raw-MJCF imports have no rangefinder ring
        model = compiled_model(robot_mjcf(gene), solver_iterations=20)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    graph = encode_robot(model)
    if policy is None:
        policy = MorphPolicy(graph.feature_dim, seed=seed)
    if not policy.accepts_feature_dim(graph.feature_dim):
        raise ValueError(f"policy feature_dim {policy.feature_dim} != graph {graph.feature_dim}")

    p0 = (np.array(data.qpos[graph.base_qadr:graph.base_qadr + 2], dtype=float)
          if graph.base_jid >= 0 else np.zeros(2))
    z0 = float(data.qpos[graph.base_qadr + 2]) if graph.base_jid >= 0 else 0.0
    # DENSE gait reward (accumulated per step) — the deep-research reward template that won the locomotion sweep:
    #   per step:  exp(-(vx - V_TARGET)^2 / 0.25) * upright_gate   # track a target forward SPEED (not max) while UP
    #            + 0.3 * height_ratio                              # stay-tall (alive) bonus
    #            - 0.5 * mean((a_t - a_{t-1})^2)                   # ACTION SMOOTHNESS (the key term)
    # The smoothness penalty turns a slow low crouch-scoot into a rhythmic UPRIGHT walk (+0.45m crouch -> +1.17m
    # upright in the A/B sweep); velocity-TRACKING (vs raw-max) gives a controlled gait, not a lunge; the upright
    # gate (z>0.7*z0) zeroes forward credit while crouched. Returned as ``gait``; other fields are unchanged.
    gait = 0.0
    dt = float(model.opt.timestep)
    z0s = z0 if z0 > 1e-6 else 1.0
    prev_x = float(p0[0])
    prev_act = None
    v_target = 0.5
    for _ in range(steps):
        obs = graph.observe(model, data)
        ranges = read_ranges(model, data, n_rays=n_rays, max_range=max_range) if with_ranges else None
        act = policy.act(obs, ranges=ranges)
        graph.apply(model, data, act, alpha=alpha)
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qpos)):
            return {"finite": False, "n_tokens": graph.n_tokens, "feature_dim": graph.feature_dim,
                    "base_displacement": 0.0, "upright": False, "gait": -1.0}
        if graph.base_jid >= 0:
            x = float(data.qpos[graph.base_qadr]); z = float(data.qpos[graph.base_qadr + 2])
            hr_t = min(1.0, max(0.0, z / z0s))
            vx = (x - prev_x) / dt
            up = 1.0 if z > 0.7 * z0s else 0.0
            smooth = 0.0 if prev_act is None else float(np.mean((act - prev_act) ** 2))
            gait += float(np.exp(-((vx - v_target) ** 2) / 0.25)) * up + 0.3 * hr_t - 0.5 * smooth
            prev_x = x
        prev_act = act
    if graph.base_jid >= 0:
        p1 = np.array(data.qpos[graph.base_qadr:graph.base_qadr + 2], dtype=float)
        disp = float(np.linalg.norm(p1 - p0))
        forward = float(p1[0] - p0[0])
        zf = float(data.qpos[graph.base_qadr + 2])
        upright = bool(zf > 0.5 * z0)
        height_ratio = float(min(1.0, max(0.0, zf / z0))) if z0 > 0 else 1.0   # continuous: stayed tall?
    else:
        disp, forward, upright, height_ratio = 0.0, 0.0, True, 1.0
    return {"finite": True, "n_tokens": graph.n_tokens, "feature_dim": graph.feature_dim,
            "base_displacement": round(disp, 3), "forward": round(forward, 3), "upright": upright,
            "height_ratio": round(height_ratio, 3), "gait": round(gait / max(1, steps), 4)}


# --- ANTI-COLLAPSE RECIPE rollout (the fix for "the learned gait doesn't walk") -------------------------
# rollout_morph above drives a torque RESIDUAL on gravity-comp: gravity-comp only holds the CURRENT (possibly
# falling) pose, so ES finds a fall-forward FLOP, not a gait (z 0.305 -> 0.08; see memory locomotion-collapse-fix).
# Three independent investigations converged on the fix, validated on CPU (a quad that WALKS upright 2000+/2400
# steps vs the old collapse): position-PD to the DEFAULT STANDING pose + a small learned offset (a self-righting
# prior — even a random policy hovers near standing), observation NORMALIZATION (the #1 ES-locomotion prerequisite),
# terminate-on-fall + a clipped-NON-NEGATIVE velocity-TRACKING reward (a fallen body earns 0 thereafter, killing
# floor-rolling; tracking a target SPEED instead of maximizing it kills the suicide-lunge). Kept as NEW functions
# so the default rollout_morph stays byte-identical (test safety); the locomotion skill path opts into these.
def recipe_obs_normalizer(gene, *, n_pol: int = 4, steps: int = 250, seed0: int = 100):
    """Running mean/std of observations under random policies (ARS V2's observation normalization). Returned as
    ``(mean, std)`` and BANKED with a recipe policy so deployment applies the SAME normalization training used."""
    import mujoco
    import numpy as np

    from virturoid.services.morph_graph import encode_robot

    model = compiled_model(robot_mjcf(gene), solver_iterations=20)
    graph = encode_robot(model)
    obs = []
    for s in range(n_pol):
        data = mujoco.MjData(model); mujoco.mj_resetData(model, data); mujoco.mj_forward(model, data)
        pol = MorphPolicy(graph.feature_dim, seed=seed0 + s)
        for _ in range(steps):
            o = graph.observe(model, data); obs.append(o.copy())
            graph.apply(model, data, pol.act(o), alpha=0.6); mujoco.mj_step(model, data)
            if not np.all(np.isfinite(data.qpos)):
                break
    A = np.concatenate(obs, axis=0)
    return A.mean(0), A.std(0) + 1e-4


# --- Adaptive per-joint PD gains: the "any robot" generalization of the locomotion recipe -----------------
# The scalar recipe (kp=32, kd=1.5) is tuned for the reference quadruped, whose actuated DOFs carry a joint-
# space (effective) inertia around _I_REF. A humanoid hip carries ~30x that inertia, so a flat kp=32 gives it a
# sluggish closed-loop natural frequency wn=sqrt(kp/I) and it folds under gravity. Holding the closed-loop wn
# and damping ratio zeta CONSTANT across bodies makes kp scale with each joint's effective inertia (kp =
# I_eff*wn^2), so the SAME transient response transfers to ANY morphology — the recipe walks a quadruped, a
# humanoid, or a heavy body without hand-retuning. Gains are a deterministic function of the body, so we
# RECOMPUTE them wherever the recipe runs (cheap: one mj_fullM) rather than banking stale vectors that would be
# wrong on a different body; the policy carries only a boolean `adaptive_gains` flag telling deploy/replay to
# take this path. See memory [[recipe-gain-generalization]].
_KP_REF, _KD_REF, _ASCALE = 32.0, 1.5, 0.4
_I_REF = 0.04359          # reference quadruped's MEDIAN actuated-DOF joint-space inertia (mj_fullM diag); FROZEN
_KP_MIN, _KP_MAX, _KD_MIN, _KD_MAX = 2.0, 192.0, 0.1, 24.0


#: A posture hold tolerates this much joint error at the actuator's FULL declared torque. It sets the stiffness
#: (``kp = tau_max / _HOLD_ERR_RAD``) and it is the whole design of the hold: 0.05 rad is ~3 deg, small enough
#: that "it held its pose" means what a reader thinks it means, and loose enough that the joint is not commanding
#: full torque against ordinary contact noise.
_HOLD_ERR_RAD = 0.05
#: Explicit-integrator stability ceilings, expressed as fractions of ``I_eff/dt`` and ``I_eff/dt^2``. Without
#: them the law below detonates on exactly the bodies it exists for: measured 2026-08-04 on an imported Boston
#: Dynamics Spot (50.3 kg, big torque limits), a stiffness read straight off ``tau_max`` gave joint damping of
#: ``kd*dt/I ~ 1.3`` — above 1, so each step overshoots further than the last — and the hold diverged to a
#: 0.594 rad tracking error and reported a robot that "will not hold its pose". Spot holds its pose fine.
_HOLD_WN_DT, _HOLD_ZETA_DT = 0.5, 0.5


def posture_hold_gains(model, data=None):
    """Per-ACTUATOR ``(kp, kd, tau_max)`` for holding a body at a fixed pose, sized from the SAME
    ``Kp ~ load / tolerated error`` reasoning a joint's actuator was itself sized by, and then clipped for
    integrator stability. Indexed by ctrl slot; non-joint transmissions get ``kp = kd = 0``.

    This is not the locomotion law (:func:`recipe_gains`) and must not be confused with it. That one fixes a
    CLOSED-LOOP NATURAL FREQUENCY so a gait feels the same across morphologies, and caps ``kp`` at ``_KP_MAX``
    (192) because a gait that routinely saturates its actuators is a gait that will not transfer. A posture hold
    has the opposite requirement: it must REJECT A STATIC LOAD, and the load is ground reaction, which is exactly
    the thing ``qfrc_bias`` does not contain. Measured on an imported Menagerie Go2: gravity compensation plus
    ``kp = 60`` leaves 0.279 rad of steady-state error — the feet are pushing ~37 N up each leg at a ~0.2 m
    lever, roughly 7.5 N.m the PD has to absorb — and the body reads as sagging when it is only softly held.
    ``kp = tau_max / 0.05`` takes the same body to 0.026 rad.

    ``data`` supplies the pose the inertia is read at (pass the body posed at the stance you intend to hold);
    omitted, it is read at ``mj_resetData``'s zero pose.
    """
    import mujoco
    import numpy as np

    if data is None:
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    M = np.zeros((model.nv, model.nv), dtype=float)
    mujoco.mj_fullM(model, M, data.qM)
    diag = np.diag(M)
    dt = float(model.opt.timestep)
    kp = np.zeros(model.nu, dtype=float)
    kd = np.zeros(model.nu, dtype=float)
    tau = np.zeros(model.nu, dtype=float)
    for u in range(model.nu):
        if int(model.actuator_trntype[u]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            continue
        j = int(model.actuator_trnid[u, 0])
        I = max(1e-4, float(diag[int(model.jnt_dofadr[j])]))
        fr = model.actuator_forcerange[u]
        t_max = float(fr[1]) if bool(model.actuator_forcelimited[u]) and fr[1] > fr[0] else 500.0
        # stiffness the actuator can actually back, then the two integrator ceilings (wn*dt and kd*dt/I)
        k = min(t_max / _HOLD_ERR_RAD, (_HOLD_WN_DT ** 2) * I / (dt * dt))
        kp[u] = k
        kd[u] = min(2.0 * float(np.sqrt(max(k, 0.0) * I)), _HOLD_ZETA_DT * I / dt)   # critically damped, clipped
        tau[u] = t_max
    return kp, kd, tau


def _effective_inertia(model, graph):
    """Per-actuated-DOF effective (joint-space) inertia: the diagonal of the dense mass matrix at the default
    pose. ``mj_fullM`` densifies the sparse ``data.qM``; ``graph.vadr`` indexes the actuated DOFs. CPU MuJoCo."""
    import mujoco
    import numpy as np
    data = mujoco.MjData(model); mujoco.mj_resetData(model, data); mujoco.mj_forward(model, data)
    M = np.zeros((model.nv, model.nv), dtype=float); mujoco.mj_fullM(model, M, data.qM)
    vadr = np.asarray(graph.vadr, dtype=int)
    return np.maximum(1e-4, np.diag(M)[vadr].astype(float))


def adaptive_recommended(model, graph=None) -> bool:
    """True when the body's joint inertia departs materially from the reference quadruped the scalar recipe was
    tuned on — a humanoid/heavy/very-asymmetric body where a flat kp=32 gives the wrong closed-loop response and
    folds. Near-reference bodies (a standard quadruped/hexapod) return False, so they KEEP the tuned scalar gains
    untouched (the anchor guarantees no regression). This is the auto-gate the product uses to turn adaptive gains
    on only where they help. CPU MuJoCo."""
    import numpy as np

    from virturoid.services.morph_graph import encode_robot
    if graph is None:
        graph = encode_robot(model)
    if graph.n_tokens == 0:
        return False
    I = _effective_inertia(model, graph)
    ratio = float(np.median(I)) / _I_REF                        # how much heavier than the reference quad
    spread = float(np.max(I) / max(1e-6, np.min(I)))            # inertia heterogeneity across joints
    # ONE-SIDED: scalar kp=32 only FAILS in the too-soft direction (a HEAVY joint folds under gravity). A joint
    # LIGHTER than the reference is merely over-stiffened by kp=32, which is safe (more stiffness != collapse, and
    # the torque clip catches saturation) — so a light-jointed dog/spider keeps the validated scalar gait. Adaptive
    # turns on only for heavier-than-reference bodies (humanoid) or very heterogeneous ones (mixed heavy+light DOFs).
    return (ratio > 2.2) or (spread > 6.0)


def recipe_gains(model, graph=None, *, ascale: float = _ASCALE):
    """Per-joint ``(kp_vec, kd_vec, ascale_vec)`` for the locomotion recipe, derived from each actuated DOF's
    effective (joint-space) inertia so the closed-loop response (natural frequency, damping ratio) is CONSTANT
    across morphologies. At the reference inertia it reproduces the tuned scalar (~32/1.5/0.4), so enabling it
    never moves the anchor body; a humanoid/heavy body gets proportionally stiffer joints and stays upright.
    Inertia is read at the DEFAULT standing pose (the PD attractor). CPU MuJoCo; deterministic in the body."""
    import numpy as np

    from virturoid.services.morph_graph import encode_robot
    if graph is None:
        graph = encode_robot(model)
    n = graph.n_tokens
    if n == 0:
        z = np.zeros(0)
        return z, z, z
    I_eff = _effective_inertia(model, graph)                    # generalized inertia per actuated DOF
    tau_max = np.asarray(graph.clamps, dtype=float)              # per-token actuator torque limit
    wn2 = _KP_REF / _I_REF
    zeta = _KD_REF / (2.0 * np.sqrt(_KP_REF * _I_REF))
    # Cap kp so a FULL-scale offset command (|tanh|=1 -> ascale rad of error) demands at most ~0.9*tau_max — the
    # stiffness never routinely saturates the actuator (the dimensionally-correct reading of the "0.9*tau_max"
    # ceiling; a raw `min(kp, 0.9*tau_max)` would instead clamp the quad's own joints to ~12 and regress it).
    # FLOOR the cap at _KP_REF so it can NEVER clip a joint below the tuned scalar — this makes the anchor EXACT
    # (kp=32.0/kd=1.5 at the reference inertia) while still bounding the much-stiffer heavy-body joints.
    kp_cap = np.maximum(_KP_REF, 0.9 * tau_max / max(1e-3, float(ascale)))
    kp = np.clip(np.minimum(I_eff * wn2, kp_cap), _KP_MIN, _KP_MAX)
    kd = np.clip(2.0 * zeta * np.sqrt(kp * I_eff), _KD_MIN, _KD_MAX)
    asc = np.full(n, float(ascale), dtype=float)
    return kp, kd, asc


# Default trot-CPG params (validated by build/_cpg_sweep.py: bare CPG walks the composed quad ~0.5 m upright,
# cadence ~6/s — the prior that ES then refines, per docs/virturoid_research_dossier.md P1). A feed-forward
# oscillation on each leg's thigh+calf joints, diagonal limbs anti-phase, gives the body a STEPPING rhythm so
# ES learns only a propulsion/stabilization RESIDUAL instead of discovering a gait from a stand-still (which
# CPU-ES cannot do — it slides or collapses). residual_scale < 1 keeps the policy from cancelling the CPG.
# ``leg_flip`` IS NOT A DIRECTION CONTROL, despite reading like one. Both branches below (lines ~546 and ~583)
# select between [pi,0,0,pi] and [0,pi,pi,0] -- the same pattern with +pi on EVERY leg, i.e. swapping which
# diagonal pair leads. On a fore-aft-symmetric leg layout that is a body SYMMETRY, not a reversal, so open-loop
# travel is identical to 3 decimal places at every ``calf_phase`` on both the composed quad and the canonical
# template (measured, task #254). It only appears to do something when a random residual rides on top. The knob
# that actually sets direction is ``calf_phase`` -- the hip-to-knee relative phase, which decides whether the foot
# pushes back or forward through stance. Kept in the dict because banked policies carry it at ``cpg_arr[5]``.
CPG_DEFAULT = {"freq": 1.5, "thigh_amp": 0.6, "calf_amp": 0.8, "calf_phase": 1.5708,
               "residual_scale": 0.3, "leg_flip": True}


def _trot_cpg_tokens(model, graph, params: dict):
    """Per-token (amp, phase) arrays for a CPG gait prior, plus a gate. Two morphology paths:
      - QUADRUPED (procedural ``leg{i}_{j}`` naming, role 1 = thigh/hip-pitch, 2 = calf/knee): DIAGONAL trot.
      - BIPED / HUMANOID (anatomical ``left_*``/``right_*`` hip-PITCH + knee naming): left/right ANTI-PHASE
        alternating gait (only the sagittal leg joints oscillate; hip yaw/roll, ankles, arms, torso stay at the
        PD default + learned residual).
    Anything else gets amp 0 (-> scalar recipe). Token k's joint is found by name via its qpos address."""
    import re

    import mujoco
    import numpy as np
    n = graph.n_tokens
    amp = np.zeros(n); phase = np.zeros(n)
    qadr2name = {int(model.jnt_qposadr[j]): (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or "")
                 for j in range(model.njnt)}
    th_a, ca_a, ca_ph = params["thigh_amp"], params["calf_amp"], params["calf_phase"]

    # PATH 1 — procedural QUADRUPED: 'leg{i}_{j}', diagonal trot (UNCHANGED; the banked quad walk depends on it).
    leg_re = re.compile(r"leg(\d+)_(\d+)")
    tok_leg = [None] * n; tok_role = [None] * n; legs = set()
    for k in range(n):
        m = leg_re.search(qadr2name.get(int(graph.qadr[k]), ""))
        if m:
            tok_leg[k] = int(m.group(1)); tok_role[k] = int(m.group(2)); legs.add(int(m.group(1)))
    legs = sorted(legs)
    if legs:
        if len(legs) == 4:
            base = [np.pi, 0.0, 0.0, np.pi] if params.get("leg_flip") else [0.0, np.pi, np.pi, 0.0]
            leg_phase = {legs[i]: base[i] for i in range(4)}  # diagonal pairs anti-phase (proven quad trot)
        else:
            # GENERAL N-leg body (hexapod/octopod/…): ALTERNATING TRIPOD (plan gap-closure N15). The bodies we
            # build are BILATERAL — steerable_quadruped mounts legs as (L,R) pairs front→back, so the leg index
            # enumerates FL,FR,ML,MR,HL,HR,... The old `π·(i%2)` grouped {0,2,4}=all-LEFT vs {1,3,5}=all-RIGHT →
            # a lateral PACE (both sides rock together) with no alternating support triangle → ≈0 net forward
            # thrust (the measured "hexapod won't walk"). The canonical hexapod tripod alternates
            # {FL,MR,HL} vs {FR,ML,HR}: within each L/R pair the two legs are anti-phase AND consecutive stations
            # flip, which is exactly `phase = π·((i//2 + i%2) % 2)` for the (L,R)-pairs enumeration (→ tripod A =
            # {0,3,4}, tripod B = {1,2,5}; generalizes to an alternating tetrapod for octopods). Quad path untouched.
            leg_phase = {lg: (np.pi * (((i // 2) + (i % 2)) % 2)) for i, lg in enumerate(legs)}
        for k in range(n):
            if tok_leg[k] is None:
                continue
            if tok_role[k] == 1:
                amp[k] = th_a; phase[k] = leg_phase[tok_leg[k]]
            elif tok_role[k] == 2:
                amp[k] = ca_a; phase[k] = leg_phase[tok_leg[k]] + ca_ph
        return amp, phase, True

    # PATH 1b — SIDE-NAMED QUADRUPED: 'leg{n}_{l|r}_{seg}' (leg1_l_0..) or '(front|hind)_leg_{l|r}_{seg}'. This is
    # what the general composer/anatomy compiler emits for the product's own dogs, and PATH 1's leg{i}_{j} regex
    # missed the side infix -> the trot-CPG silently fell to the scalar recipe (the GPU dog trained a gait that then
    # collapsed on CPU deploy for want of its prior). Classify by leg identity + segment DEPTH (shallowest actuated
    # joint = hip swing, deepest = knee lift); diagonal trot over the 4 legs (base [0,pi,pi,0] on the sorted keys
    # -> {FL,HR} vs {FR,HL} anti-phase, the proven quad pattern).
    side_re = re.compile(r"(?:(front|hind)_)?leg(\d+)?_([lr])_(\d+)")
    tok_key = [None] * n; tok_seg = [None] * n; leg_segs: dict = {}
    for k in range(n):
        mm = side_re.search(qadr2name.get(int(graph.qadr[k]), ""))
        if mm:
            key = f"{mm.group(1) or ''}{mm.group(2) or ''}_{mm.group(3)}"   # 'front_l' / '1_l' etc.
            tok_key[k] = key; tok_seg[k] = int(mm.group(4))
            leg_segs.setdefault(key, set()).add(int(mm.group(4)))
    if len(leg_segs) == 4:
        keys = sorted(leg_segs)
        base = [0.0, np.pi, np.pi, 0.0] if not params.get("leg_flip") else [np.pi, 0.0, 0.0, np.pi]
        leg_ph = {keys[i]: base[i] for i in range(4)}
        # AXIS-AWARE: swing the SAGITTAL/stride joints (rotate the foot FORE-AFT, world-y axis), HOLD the hip
        # ABDUCTION (world-x, lateral) neutral for balance. A correct quad leg is abduction(seg0)+hip(seg1)+
        # knee(seg2); swinging the abduction instead of the hip paddles the foot sideways -> backward/unstable
        # creep. World axis needs the forward kinematics, so mj_forward once here (rollout-setup cost only).
        _d = mujoco.MjData(model); mujoco.mj_forward(model, _d)
        qadr2jnt = {int(model.jnt_qposadr[j]): j for j in range(model.njnt)}
        by_leg: dict = {}
        for k in range(n):
            if tok_key[k] is None:
                continue
            j = qadr2jnt.get(int(graph.qadr[k]))
            if j is None:
                continue
            b = int(model.jnt_bodyid[j]); wa = _d.xmat[b].reshape(3, 3) @ np.asarray(model.jnt_axis[j])
            is_abd = abs(wa[0]) > abs(wa[1]) and abs(wa[0]) > abs(wa[2])    # rotates about world fore-aft = abduction
            by_leg.setdefault(tok_key[k], []).append((tok_seg[k], k, is_abd))
        walked = False
        for key, joints in by_leg.items():
            stride = sorted((s, k) for (s, k, abd) in joints if not abd)    # fore-aft joints, shallow -> deep
            if not stride:
                continue
            hip_k, knee_k = stride[0][1], stride[-1][1]
            amp[hip_k] = th_a; phase[hip_k] = leg_ph[key]                   # shallowest stride joint = hip swing
            if knee_k != hip_k:
                amp[knee_k] = ca_a; phase[knee_k] = leg_ph[key] + ca_ph     # deepest stride joint = knee lift
            walked = True
        if walked:
            return amp, phase, True
        # FALLBACK (leg with no distinguishable fore-aft joint, e.g. legacy all-one-axis bodies): swing by depth.
        for k in range(n):
            if tok_key[k] is None:
                continue
            segs_here = sorted(leg_segs[tok_key[k]])
            if tok_seg[k] == segs_here[0]:
                amp[k] = th_a; phase[k] = leg_ph[tok_key[k]]
            elif tok_seg[k] == segs_here[-1]:
                amp[k] = ca_a; phase[k] = leg_ph[tok_key[k]] + ca_ph
        return amp, phase, True

    # PATH 2 — BIPED / HUMANOID by anatomical naming: left/right hip-PITCH (thigh) + knee/shin (calf), L/R
    # anti-phase. Side is matched by full word ("left"/"right") OR by the ``l_``/``r_`` prefix our generated
    # humanoid uses (``l_thigh_joint`` / ``r_shin_joint``), and the calf by knee/calf/shin — so OUR generated
    # humanoid gets the stepping prior too (without it, CPU-ES can only stand-and-drift, never step).
    side_phase = {"left": 0.0, "right": np.pi}                # alternating-leg gait
    found = {"left": False, "right": False}
    for k in range(n):
        nm = qadr2name.get(int(graph.qadr[k]), "").lower()
        if "left" in nm or nm.startswith("l_"):
            side = "left"
        elif "right" in nm or nm.startswith("r_"):
            side = "right"
        else:
            continue
        if ("hip" in nm and "pitch" in nm) or "thigh" in nm:  # thigh-equivalent (sagittal hip swing)
            amp[k] = th_a; phase[k] = side_phase[side]; found[side] = True
        elif "knee" in nm or "calf" in nm or "shin" in nm:    # calf-equivalent (knee / shin)
            amp[k] = ca_a; phase[k] = side_phase[side] + ca_ph; found[side] = True
    if found["left"] and found["right"]:
        return amp, phase, True
    # GEN-2 GENERAL FALLBACK: the name-paths above missed (an LLM hexapod names legs front_leg_1_l_0, a spider
    # / snake / novel body has no leg{n}_{l|r} at all). Instead of the scalar shuffle (0/20 tokens, the measured
    # "hexapods don't work"), synthesize a wave gait from the STRUCTURE via the gait engine — any leg count, or
    # a serpenoid spine. The quad/biped paths above stay byte-identical so banked policies are untouched.
    try:
        from virturoid.services.gait_engine import wave_gait
        return wave_gait(model, graph, params)
    except Exception:  # noqa: BLE001 - if discovery fails, fall back to the scalar recipe (never crash a rollout)
        return amp, phase, False


def extract_gait_params(gene) -> dict | None:
    """Extract the deterministic trot-CPG gait as exportable joint-target params, or None if ``gene`` isn't a
    recognized legged body (manipulator / unknown morphology). This is the SAME feed-forward gait
    ``recipe_rollout_morph`` drives -- ``target[j] = default_pose[j] + amplitude[j]*sin(2*pi*freq*t + phase[j])`` --
    MINUS the learned residual, so a deployed PD / ros2_control loop tracking these joint-position targets
    reproduces the exported walk. Pure data (no policy weights), so it round-trips to a standalone controller."""
    import mujoco
    import numpy as np

    from virturoid.services.morph_graph import encode_robot

    model = compiled_model(robot_mjcf(gene), solver_iterations=20)
    data = mujoco.MjData(model); _reset_to_rest(model, data); mujoco.mj_forward(model, data)
    graph = encode_robot(model)
    if graph.base_jid < 0 or graph.n_tokens == 0:               # fixed-base / no actuators: nothing to walk
        return None
    amp, phase, gate = _trot_cpg_tokens(model, graph, CPG_DEFAULT)
    if not gate:                                                # not a recognizable legged body -> no gait program
        return None
    qadr = np.asarray(graph.qadr, dtype=int)
    act_u = np.asarray(graph.act_u, dtype=int)
    default_pose = [float(data.qpos[a]) for a in qadr]          # the DEFAULT standing pose (the gait baseline)
    joint_names: list[str] = []
    limits: list[list[float]] = []
    for u in act_u:                                             # one actuated joint per token, token order preserved
        jid = int(model.actuator_trnid[int(u), 0])
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        joint_names.append(nm or f"joint_{jid}")
        if bool(model.jnt_limited[jid]):
            limits.append([float(model.jnt_range[jid][0]), float(model.jnt_range[jid][1])])
        else:
            limits.append([-3.14159265, 3.14159265])
    return {
        "policy_type": "trot_cpg_gait",
        "joint_names": joint_names,
        "default_pose": default_pose,
        "amplitude": [float(a) for a in np.asarray(amp).ravel()],
        "phase_offset": [float(p) for p in np.asarray(phase).ravel()],
        "frequency_hz": float(CPG_DEFAULT["freq"]),
        "position_limits": limits,
    }


def upright_height_ratio(n_feet: int) -> float:
    """Per-body "upright" stance-height threshold tau: how high (as a fraction of the standing z0) the trunk must
    ride to count as *genuinely upright for this morphology* (WS3). A hexapod/octopod is statically stable in a
    LOW tripod crouch and every hexapod-RL paper walks at ~0.15 m with NO upright reward at all
    (arXiv:2511.03167) -- so gating a low, properly-stepping tripod as "not upright" (the old hardcoded z>0.7*z0)
    was a quad-tuned cliff, not a morphology-correct bar. Quad/biped keep 0.70 (L1 baseline byte-identical);
    more legs -> a lower natural stance. Paired with the ``support_frac`` companion so the bar moves SIDEWAYS to
    morphology-correct (a low tripod must still show real stepping support), never DOWN to "easy"."""
    if n_feet >= 7:
        return 0.50                                             # octopod / decapod: broad, low, statically stable
    if n_feet >= 5:
        return 0.55                                             # hexapod: alternating-tripod low stance
    return 0.70                                                 # quad / biped / tripod: unchanged (L1 preserved)


def recipe_rollout_morph(gene, policy: MorphPolicy | None = None, *, steps: int = 900, kp: float = 32.0,
                         kd: float = 1.5, ascale: float = 0.4, vtgt: float = 0.3, normalizer=None,
                         adaptive: bool = False, cpg: dict | None = None, model_perturb=None,
                         seed: int = 0, record_frames: bool = False, frame_every: int = 5,
                         decimation: int = 1, action_lpf: float = 0.0, sphere_feet: bool = False,
                         command_schedule: list | None = None, record_actuation: bool = False,
                         real_actuator: bool = False, record_qpos: bool = False) -> dict:
    """Drive ``gene`` with the anti-collapse RECIPE: position-PD to the default standing pose + learned offset,
    obs normalization (``normalizer=(mean,std)``), terminate-on-fall, clipped-non-negative velocity-tracking
    reward. Returns ``gait`` (recipe reward meaned over the horizon — the training fitness), ``forward`` travel,
    ``height_ratio``, ``alive`` step count, ``survived``, and ``frames`` (for rendering). CPU MuJoCo; the SAME
    policy object drives any morphology (this is what actually produces an UPRIGHT WALK).

    ``policy=None`` is NOT an open-loop / zero-residual baseline -- it constructs a RANDOM ``MorphPolicy``
    (``rng.normal(0, 0.3)`` weights, below), whose residual reaches ~0.06 rad, i.e. ~10% of ``thigh_amp``. On a
    body the CPG drives well that is a small perturbation, but on a composed quad -- where the prior yields almost
    no thrust -- the random residual DOMINATES the result: measured over 10 seeds, travel is -0.012 +/- 0.221 m
    (6/10 negative) versus +0.455 +/- 0.100 m (0/10 negative) on the canonical fanned template. So a single
    ``policy=None`` rollout of a composed body measures the SEED, not the body. For a true open-loop CPG, pass a
    ``MorphPolicy`` with zeroed ``_arrs`` (verified byte-identical to ``cpg["residual_scale"] = 0.0``)."""
    import mujoco
    import numpy as np

    from virturoid.services.morph_graph import encode_robot

    # deploy==train: a banked policy carries its own decimation/LPF/sphere-feet config (meta[6..8]); adopt it when
    # the caller didn't override, so ANY rollout of a banked policy reproduces its training contact model + rate.
    if policy is not None:
        sphere_feet = sphere_feet or bool(getattr(policy, "sphere_feet", False))
        if decimation == 1:
            decimation = int(getattr(policy, "decimation", 1) or 1)
        if action_lpf == 0.0:
            action_lpf = float(getattr(policy, "action_lpf", 0.0) or 0.0)
    model = compiled_model(robot_mjcf(gene), solver_iterations=20)
    if sphere_feet or model_perturb is not None:             # BOTH transforms mutate the model in place, but
        import copy                                          # compiled_model returns a SHARED lru_cached MjModel —
        model = copy.deepcopy(model)                         # mutating it would corrupt the cache (and DR would
    if sphere_feet:                                          # T1.4: manifold-invariant sphere feet + feet-only collision
        from virturoid.services.sphere_feet import apply_sphere_feet   # (default off -> untouched -> byte-identical)
        apply_sphere_feet(model)                             # applied on train + deploy compile so contact model matches
    if model_perturb is not None:                            # sim2real: randomize dynamics in-place (gain/mass/damping)
        model_perturb(model)                                 # default None -> untouched -> byte-identical rollout
    data = mujoco.MjData(model); mujoco.mj_resetData(model, data); mujoco.mj_forward(model, data)
    graph = encode_robot(model)
    if policy is None:
        policy = MorphPolicy(graph.feature_dim, seed=seed)
    if not policy.accepts_feature_dim(graph.feature_dim):
        raise ValueError(f"policy feature_dim {policy.feature_dim} != graph {graph.feature_dim}")
    # Phase-5 topo-bias: a policy trained WITH the topology attention bias must DEPLOY with it too, or the
    # learned control mismatches. Compute the body's hop-distance matrix once (None for non-topo policies ->
    # act() ignores it -> byte-identical). Morphology-agnostic: recomputed per body, so it transfers.
    hop = None
    if getattr(policy, "topo_bias", False):
        from virturoid.services.topo_pe import hop_distance_matrix
        hop = np.asarray(hop_distance_matrix(graph.parent), dtype=int)
    if graph.base_jid < 0 or graph.n_tokens == 0:            # fixed-base / no actuators: nothing to walk
        return {"finite": True, "gait": 0.0, "forward": 0.0, "height_ratio": 1.0, "alive": steps,
                "survived": True, "speed": 0.0, "frames": [], "n_tokens": graph.n_tokens,
                "feature_dim": graph.feature_dim}
    if normalizer is None and getattr(policy, "obs_mean", None) is not None:
        normalizer = (policy.obs_mean, policy.obs_std)       # a banked recipe policy carries its own normalizer
    mean = std = None
    if normalizer is not None:
        mean = np.asarray(normalizer[0], dtype=float); std = np.asarray(normalizer[1], dtype=float)
    bq = graph.base_qadr; z0 = float(data.qpos[bq + 2]) or 1.0
    qadr = np.asarray(graph.qadr, dtype=int); vadr = np.asarray(graph.vadr, dtype=int)
    act_u = np.asarray(graph.act_u, dtype=int); clamps = np.asarray(graph.clamps, dtype=float)
    q_def = np.array([float(data.qpos[a]) for a in qadr])    # the DEFAULT standing pose (the PD attractor)
    act_knee = act_qdmax = None
    if real_actuator:                                        # B1: replace the constant torque clip with the REAL
        from virturoid.services.actuator_model import clamp_torque as _clamp_torque, knee_speed   # 4-quadrant
        from virturoid.services.component_catalog import select_actuator   # torque-speed envelope so the motion is
        act_knee = np.empty(graph.n_tokens); act_qdmax = np.empty(graph.n_tokens)   # construction (same clamp the
        for _k in range(graph.n_tokens):                    #   MJX trainer applies -> deploy==train on real motors)
            _sv = select_actuator(float(clamps[_k]), margin=1.0)   # smallest servo covering this joint's torque
            act_qdmax[_k] = _sv.max_speed_radps; act_knee[_k] = knee_speed(_sv.max_speed_radps)
    # PER-JOINT GAINS: adaptive (inertia-scaled, the "any robot" path) when requested OR when the banked policy
    # was trained adaptive; otherwise broadcast the scalar recipe gains. Scalars stay byte-identical (np.full of a
    # constant), so default callers + test_recipe_forward_score_matches_rollout are unchanged.
    if adaptive or bool(getattr(policy, "adaptive_gains", False)):
        # always derive adaptive gains at the canonical _ASCALE so train==score==replay==build-replay exactly
        # (the replay/build sites call recipe_gains with the default too — never forward a per-rollout ascale here).
        kp_v, kd_v, as_v = recipe_gains(model, graph)
    else:
        kp_v = np.broadcast_to(np.asarray(kp, dtype=float), (graph.n_tokens,))
        kd_v = np.broadcast_to(np.asarray(kd, dtype=float), (graph.n_tokens,))
        as_v = np.broadcast_to(np.asarray(ascale, dtype=float), (graph.n_tokens,))
    # TROT-CPG PRIOR (gated): feed-forward leg oscillation gives the body a stepping rhythm so the policy learns
    # only a propulsion/stabilization RESIDUAL. Inactive (cpg_on False / res_scale 1.0) -> identical scalar recipe.
    cpg_on = False; res_scale = 1.0; cpg_amp = cpg_phase = None; cpg_freq = 0.0; _two_pi = 2.0 * np.pi
    if cpg is None:
        cpg = getattr(policy, "cpg", None)                   # a banked CPG-trained policy carries its own CPG prior
    if cpg:
        cpg_amp, cpg_phase, _gate = _trot_cpg_tokens(model, graph, cpg)
        if _gate:
            cpg_on = True; cpg_freq = float(cpg["freq"]); res_scale = float(cpg.get("residual_scale", 0.3))
    x0 = float(data.qpos[bq]); px = x0; R = 0.0; a_prev = None; alive = steps; hr = 1.0
    dt = float(model.opt.timestep)
    # --- OPT-IN reactive lateral-balance controller (default OFF -> _bal_on False -> byte-identical) ---
    # A pure scripted trot is OPEN-LOOP: once the trunk starts to tip there is no feedback to catch it, so the
    # body rolls over monotonically (measured roll 0 -> -67deg -> fall @ ~step 450). Real quadrupeds hold lateral
    # balance with active HIP-ABDUCTION control. When the caller passes balance_kp/kd or stance_splay in `cpg`, we
    # (a) SPLAY the legs outward for a wider passive base and (b) add roll + roll-rate feedback on the abduction
    # joints — a differential leg "length" (abduction shortens vertical reach): lengthen the dropping side, shorten
    # the rising side, to right the trunk. World fore-aft-axis joints are abduction; side = joint-anchor world-y
    # sign. Targets clamped to the abduction joint range. Off by default -> no test touches this path.
    _bal_kp = float(cpg.get("balance_kp", 0.0)) if cpg else 0.0
    _bal_kd = float(cpg.get("balance_kd", 0.0)) if cpg else 0.0
    _splay = float(cpg.get("stance_splay", 0.0)) if cpg else 0.0
    _bal_on = bool(_bal_kp or _bal_kd or _splay)
    _bal_side = np.zeros(graph.n_tokens); _bal_lo = np.zeros(graph.n_tokens); _bal_hi = np.zeros(graph.n_tokens)
    _bvj = int(model.jnt_dofadr[graph.base_jid])
    if _bal_on:
        _q2j = {int(model.jnt_qposadr[j]): j for j in range(model.njnt)}
        for k in range(graph.n_tokens):
            j = _q2j.get(int(qadr[k]))
            if j is None:
                continue
            b = int(model.jnt_bodyid[j]); wa = data.xmat[b].reshape(3, 3) @ np.asarray(model.jnt_axis[j])
            if abs(wa[0]) > abs(wa[1]) and abs(wa[0]) > abs(wa[2]):        # world fore-aft axis = hip abduction
                _bal_side[k] = 1.0 if float(data.xanchor[j][1]) >= 0 else -1.0
                _rng = model.jnt_range[j] if bool(model.jnt_limited[j]) else (-0.6, 0.6)
                _bal_lo[k] = float(_rng[0]); _bal_hi[k] = float(_rng[1])
    _roll_prev = 0.0                                             # finite-difference roll-rate state (frame-independent)
    frames = [] if record_frames else None
    # qpos snapshots (full generalized coords) for HONEST off-line replay: unlike the geom-pose frames (viewer
    # JSON), qpos can be re-loaded into MjData to RENDER a real GIF, so any policy's true motion is inspectable
    # (crouch vs upright, stepping vs slide) — the verification discipline that stops over-claiming from a few frames.
    qpos_frames = [] if record_qpos else None
    tau_trace = [] if record_actuation else None    # B1 BOM cert: per-step APPLIED torque + joint speed per token
    qv_trace = [] if record_actuation else None     #   (post-clip torque that produced the motion; must be real-servo feasible)
    capture = None
    if record_frames:
        from virturoid.services.pick_place_controller import _capture_geom_frame
        capture = _capture_geom_frame
    # foot-contact CADENCE + sustained-upright tracking, so the locomotion gate can tell a real WALK (feet lift and
    # alternate, trunk held high) from an upright SLIDE (feet never leave the floor -> 0 cadence) — the anti-Goodhart
    # signal the gameable raw-displacement KPI lacked. FEET AS FOOT CLEARANCE, by the crawl's own rule
    # (_FootClearance): one foot per leg, its lowest point, measured from where it stands, so the two verdict paths
    # count the same feet. The upright bar below follows the LEG count now, as upright_height_ratio intends; it was
    # fed a geom count (12 to 18 on the composed bodies), which held every composed quadruped to the octopod's 0.50.
    # MEASURED 2026-10-11, 108 rollouts (9 composed bodies x zero / random seed-0 residual x CPG on / off x 900,
    # 1500, 6000 steps): forward byte-identical; the same 19 CREDIBLE before and after; 10 change class without
    # touching credibility (a dog and a cat standing still under a random residual, FORWARD BUT SHORT -> SLIDE, their
    # 1.3 to 2.2 lifts/s were collars; the hexapod under the CPG, SLIDE -> SHORT / MILLS, its 18 "feet" read support
    # 0.003 to 0.05 and its 6 read 0.43 to 0.73); upright_frac falls by at most 0.141, on a giraffe that falls anyway.
    from virturoid.services.appendage_map import build_appendage_map
    feet = _FootClearance(model, data, build_appendage_map(model).legs, act_u)
    foot_h = np.empty((steps + 1, feet.n))                  # row 0 = the state the first step starts from
    foot_h[0] = feet.heights(data)
    feet.begin_skid()
    up_steps = 0
    inv = _Inversion()                                      # did it go upside down (measurement only)
    tau_up = upright_height_ratio(feet.n)                   # per-body upright stance-height threshold (WS3)
    # COMMAND-TRACKING (WS8): with a command_schedule = [(vx_cmd, n_steps), ...] measure how well the body's
    # forward SPEED tracks a time-varying commanded speed. A constant "always walk forward" gait can't slow/stop/
    # reverse -> high error -> low track_score. L6_command_track is scored on tracking, so a constant gait FAILS.
    cmd_seq = None; terr = 0.0; tsteps = 0
    cmd_conditioned = bool(getattr(policy, "command_conditioned", False)) if policy is not None else False
    phase_obs_deploy = bool(getattr(policy, "phase_obs", False)) if policy is not None else False   # P1 clock (meta[9])
    _zero_rng = None
    if command_schedule:
        cmd_seq = []
        for vx_c, n in command_schedule:
            cmd_seq.extend([float(vx_c)] * int(n))
        if cmd_conditioned:                                 # a conditioned policy READS the command (perception token)
            _zero_rng = np.zeros(max(0, int(getattr(policy, "percept_dim", 8)) - 2))
    dec = max(1, int(decimation))                            # CONTROL DECIMATION (plan v2 T1.1): recompute the
    lpf = float(action_lpf)                                  #   learned action only every `dec` physics steps and
    a = a_filt = None                                        #   HOLD it between (the CPG clock + PD loop still run
    for t in range(steps):                                   #   every step). dec=1 + action_lpf=0 -> byte-identical.
        if t % dec == 0:
            obs = policy.adapt_observation(graph.observe(model, data))
            if mean is not None:
                obs = (obs - mean) / std
            if phase_obs_deploy and cpg_on:                  # P1 phase-clock: feed the global gait clock [sin,cos] via
                _mp = _two_pi * cpg_freq * t * dt            #   the percept token (slots 8-9) — the SAME master phase
                a_raw = policy.act(obs, ranges=np.zeros(8),  #   the CPG uses, so deploy==train (trainer feeds the same)
                                   cmd=[float(np.sin(_mp)), float(np.cos(_mp))], hop=hop)
            elif cmd_conditioned and cmd_seq is not None:    # feed the current command to a conditioned policy (WS8)
                _vc = cmd_seq[min(t, len(cmd_seq) - 1)]
                a_raw = policy.act(obs, ranges=_zero_rng, cmd=[_vc, 0.0], hop=hop)
            else:
                a_raw = policy.act(obs, hop=hop)             # ACTION LPF (plan v2 T1.2): EMA-smooth the offset at the
            a_filt = a_raw if a_filt is None else lpf * a_filt + (1.0 - lpf) * a_raw   # control rate (Playground ~5Hz
            a = a_filt                                       #   filter); lpf=0 -> a=a_raw -> unchanged.
        cphase = _two_pi * cpg_freq * t * dt if cpg_on else 0.0
        _bal = 0.0
        if _bal_on:                                             # righting signal from CURRENT trunk roll + roll-rate
            _bq = data.qpos[bq + 3:bq + 7]; _bw = float(_bq[0]); _bx = float(_bq[1]); _by = float(_bq[2]); _bz = float(_bq[3])
            _roll = float(np.arctan2(2.0 * (_bw * _bx + _by * _bz), 1.0 - 2.0 * (_bx * _bx + _by * _by)))
            _rrate = (_roll - _roll_prev) / dt; _roll_prev = _roll   # finite-diff rate: unambiguous sign for damping
            _bal = _bal_kp * _roll + _bal_kd * _rrate
        if record_actuation:
            _tau_row = np.empty(graph.n_tokens); _qv_row = np.empty(graph.n_tokens)
        for k in range(graph.n_tokens):
            cpg_off = float(cpg_amp[k] * np.sin(cphase + cpg_phase[k])) if cpg_on else 0.0
            tgt = q_def[k] + cpg_off + res_scale * as_v[k] * float(np.tanh(a[k]))
            if _bal_on and _bal_side[k] != 0.0:                 # splay outward + differential-length roll correction
                tgt = min(_bal_hi[k], max(_bal_lo[k], tgt + _bal_side[k] * (_splay - _bal)))
            qv_k = float(data.qvel[vadr[k]])
            tau = kp_v[k] * (tgt - float(data.qpos[qadr[k]])) - kd_v[k] * qv_k
            if real_actuator:                               # B1: the SAME four-quadrant clamp the MJX trainer uses
                tau_applied = float(_clamp_torque(tau, qv_k, clamps[k], act_knee[k], act_qdmax[k], xp=np))
            else:
                tau_applied = float(np.clip(tau, -clamps[k], clamps[k]))
            data.ctrl[act_u[k]] = tau_applied
            if record_actuation:
                _tau_row[k] = tau_applied; _qv_row[k] = qv_k    # APPLIED torque (what produced the motion) + joint speed
        if record_actuation:
            tau_trace.append(_tau_row); qv_trace.append(_qv_row)
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qpos)):
            alive = t; break
        feet.note_skid(data, dt, data.qpos[bq], data.qpos[bq + 1], data.qpos[bq + 2])  # skid + timing (measurement)
        if record_frames and t % frame_every == 0:
            frames.append(capture(data, model))
        if record_qpos and t % frame_every == 0:
            qpos_frames.append(data.qpos.copy())
        q = data.qpos[bq + 3:bq + 7]
        upr = 1.0 - 2.0 * (float(q[1]) ** 2 + float(q[2]) ** 2)   # world-up . body-up (orientation)
        if upr < 0.0:                                             # past 90 deg of tilt: UPSIDE DOWN (_Inversion)
            inv.note(t, q, upr)
        z = float(data.qpos[bq + 2]); hr = min(1.0, max(0.0, z / z0)); x = float(data.qpos[bq])
        vx = (x - px) / dt; px = x
        if cmd_seq is not None:                                   # accumulate command-tracking error (WS8)
            _vc = cmd_seq[min(t, len(cmd_seq) - 1)]
            terr += (vx - _vc) ** 2; tsteps += 1
        if z < 0.5 * z0:                                          # FALLEN -> terminate (stop earning)
            alive = t; break
        up = min(1.0, max(0.0, (z - 0.5 * z0) / (0.2 * z0)))      # CONTINUOUS upright ramp (mirror of the GPU
        #   trainer fix): a smooth gradient out of a crouch instead of a binary z>0.7 cliff that paid exactly 0
        #   the instant z dipped, leaving a half-collapsed body no signal to climb back up.
        sm = 0.0 if a_prev is None else float(np.mean((a - a_prev) ** 2))
        R += max(0.0, float(np.exp(-((vx - vtgt) ** 2) / 0.25)) * up + 0.2 * up + 0.15 * max(0.0, upr) - 0.3 * sm)
        a_prev = a
        if z > tau_up * z0 and upr > 0.6:                         # sustained-upright fraction at the body's MORPHOLOGY
            up_steps += 1                                        #   stance height (tau_up: quad/biped 0.7, hex 0.55,
        #   octopod+ 0.5 -- WS3 per-body upright; a low tripod is upright FOR A HEXAPOD, cite arXiv:2511.03167)
        foot_h[t + 1] = feet.heights(data)                       # foot LIFTOFF count -> cadence (a slide never lifts)
    # TRIPOD-SUPPORT companion (WS3): a genuine stepping step has SOME feet down (support) AND some up (swing); a
    # flat slide plants ALL feet every step. Both are read once the rollout is over (see _FootClearance.count).
    lifts, support_steps = feet.count(foot_h[:alive + 1])
    forward = float(data.qpos[bq] - x0)
    _T = max(1, alive) * dt
    cadence = round(lifts / _T, 2)                                # foot liftoffs per second (0 for a stiff slide)
    upright_frac = round(up_steps / max(1, alive), 3)            # fraction of alive steps upright at stance height
    support_frac = round(support_steps / max(1, alive), 3)      # fraction of alive steps in genuine stepping support
    # ``speed`` is the requested-horizon average used by reports/selection: a
    # body that moves briefly then falls cannot advertise a high speed merely
    # because its denominator stopped early. ``active_speed`` is retained as a
    # diagnostic for the interval before termination.
    horizon_speed = forward / max(1, steps) / dt
    active_speed = forward / max(1, alive) / dt
    _by_height = bool(alive >= steps and hr > 0.6)               # the height test, all `survived` used to be
    out = {"finite": True, "gait": round(R / max(1, steps), 4), "forward": round(forward, 3),
           "height_ratio": round(hr, 3), "alive": alive,
           "survived": _by_height and inv.at is None,              # upside down is a fall (_Inversion)
           "speed": round(horizon_speed, 3), "active_speed": round(active_speed, 3), "frames": frames or [],
           "cadence": cadence, "upright_frac": upright_frac, "support_frac": support_frac,
           "upright_tau": round(tau_up, 3), "n_feet": int(feet.n),
           "n_tokens": graph.n_tokens, "feature_dim": graph.feature_dim}
    out.update(inv.disclose(alive, _by_height))                  # {} unless it went upside down
    out.update(feet.skid_disclosure())                           # {} unless it travelled
    out.update(feet.timing_disclosure())                         # duty, flights: walk or run
    if record_qpos:
        out["qpos_frames"] = qpos_frames or []
    if record_frames and z0:
        out["z0"] = float(z0)                                    # nominal standing height, for the render camera
    if cmd_seq is not None:                                       # WS8: RMS speed-tracking error -> a legged_gym
        track_err = (terr / max(1, tsteps)) ** 0.5              #   exp(-err^2/sigma^2) score (higher = better; a
        out["track_err"] = round(track_err, 4)                 #   constant gait mistracks a varied command -> low)
        out["track_score"] = round(float(np.exp(-(track_err ** 2) / 0.05)), 4)
    if record_actuation and tau_trace:                           # B1: (T, n_tokens) applied-torque + joint-speed
        out["tau_cmd"] = np.asarray(tau_trace)                  #   traces for the executable-on-BOM certificate
        out["qvel"] = np.asarray(qv_trace)                      #   (token order == graph.act_u == BOM joint order)
        out["clamps"] = np.asarray(clamps)                     #   per-joint torque CAPACITY -> sizes the real servo
        # ...and WHICH JOINT each column is, by name. "token order == BOM joint order" was true and was still
        # only a comment, so the certificate had no way to look a column's part up in bom.json and instead
        # re-derived one from the clamp -- which is how one package came to ship two motor selections. The
        # compiler emits `<motor name="{segment}_motor">`, so the segment name is recoverable exactly.
        _nm = []
        for _u in act_u:
            _a = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, int(_u)) or ""
            _nm.append(_a[:-6] if _a.endswith("_motor") else _a)
        out["joint_segments"] = _nm
    return out


def rollout_deployed_morph_policy(gene, policy: MorphPolicy, *, steps: int = 900,
                                  record_qpos: bool = True) -> dict:
    """Evaluate a policy under the controller convention stored in its artifact.

    Recipe/CPG policies carry a PD-to-default gait prior and observation normalization.  Measuring them with
    the residual-only rollout changes the controller and can falsely report a trained policy as fallen.  Plain
    policies keep the legacy residual rollout.  The controller tag makes controller selection auditable.

    ``record_qpos`` defaults ON (v7-F2): without the qpos trace, ``gait_quality.classify()`` silently SKIPS its
    ROLL/PITCH gate — so a learned policy that rolled over could read CREDIBLE while the scripted gaits (which
    always record) get the full bar. Deploy/banking/recall screens must judge learned == scripted; the tiny
    per-5-step qpos copy is the price of an un-gameable verdict.

    Routing honours the artifact's EXPLICIT recipe marker (``recipe_control``, meta[11]) FIRST. Deriving "is this
    a recipe policy?" from obs_mean/cpg alone misrouted every GPU run trained WITHOUT ``--cpg``: the trainer banks
    no obs normalizer, and ``default_training_recipe`` only turns cpg on for >=3 legs, so bipeds, humanoids and
    non-legged bodies were scored under the legacy residual controller they were never trained with (task #257).
    The recipe path also restores the deploy==train knobs the residual rollout drops — ``recipe_rollout_morph``
    adopts the artifact's own ``decimation`` (meta[6]) and ``sphere_feet`` (meta[8])."""
    recipe = getattr(policy, "recipe_control", None)
    if recipe is None:
        # UNMARKED: an artifact saved before meta[11] existed, or an in-memory policy. A checkpoint already on disk
        # can never be retro-marked, so instead of guessing a controller for it we keep the OLD heuristic verbatim
        # — backward compatibility is the point, pre-marker artifacts must route EXACTLY as they did before.
        recipe = getattr(policy, "obs_mean", None) is not None or getattr(policy, "cpg", None) is not None
    if recipe:
        result = dict(recipe_rollout_morph(gene, policy, steps=steps, record_qpos=record_qpos))
        result["deployment_controller"] = "recipe_cpg"
        return result
    result = dict(rollout_morph(gene, policy, steps=steps))    # residual legacy: never bankable (no gait evidence)
    result["deployment_controller"] = "residual"
    return result


# (freq, hip_amp, knee_amp, kp, kd) op-points for the per-body gait tune. The quad walks near the DEFAULT; a
# many-leg body needs a bigger stride at a lower freq. STIFFNESS (kp/kd) is a first-class tune dimension — MEASURED
# (flywheel_breakthrough_plan): the freq/amp-only grid CROUCHed bodies the un-gameable classify() gate rejected,
# while a stiffer leg (kp 120-250) crosses them to CREDIBLE (a spindly quad: CROUCH->CREDIBLE only at kp 250).
# Additive + never-regress: the soft default stays first (cheap quad fast-path), stiffness entries only ADD
# credible op-points the old grid could not reach. Entries may be 3-tuples (legacy) or 5-tuples (with kp,kd).
_GAIT_TUNE_GRID = [(1.5, 0.9, 1.0, 32.0, 1.5), (1.5, 0.9, 1.0, 120.0, 6.0), (1.5, 0.9, 1.0, 250.0, 10.0),
                   (1.0, 1.3, 0.9, 32.0, 1.5), (1.0, 1.7, 0.9, 60.0, 3.0), (1.5, 1.3, 0.9, 120.0, 6.0),
                   (1.0, 1.7, 0.6, 32.0, 1.5), (2.0, 0.9, 1.0, 180.0, 8.0), (1.5, 0.4, 0.6, 120.0, 6.0)]
# NB the absolute (freq, kp, kd) above are RELATIVE to the canonical reference body: tune_crawl_gait rescales
# each candidate by default_gait_for(gene) so the lattice explores the same SHAPE of gait around whatever
# op-point this body's own size implies. Five extra rows hand-found by sweeping two named animals used to live
# here; the scaling law replaced them, because a table only ever covers the bodies someone already swept.


def tune_crawl_gait(gene, *, steps: int = 800, grid=None, cache: bool = True, as_shipped: bool = False) -> dict:
    """Find an open-loop crawl-gait op-point (freq, hip_amp, knee_amp, kp, kd) that makes THIS body a CREDIBLE
    WALK, and cache it on ``gene.metadata['gait_params']`` so verify/deploy reuse it. The default is tuned for the
    quad; a many-leg body needs a different stride/freq and STIFFNESS (measured: kp/kd is what crosses many bodies
    from CROUCH to a credible walk). CACHE-ONLY-IF-CREDIBLE (never regress): only override the default when a
    config is a genuine CREDIBLE WALK confirmed by a 2nd longer rollout. If nothing is robustly credible, we leave
    the default untouched and say so honestly (that body needs learn_gait). Deterministic; no policy, no GPU.

    ``as_shipped`` tunes the controller a package ships (see ``crawl_gait_rollout``) instead of the default law."""
    from virturoid.services.gait_quality import classify
    grid = grid or _GAIT_TUNE_GRID

    def _norm(cfg):                                     # accept 3-tuple (legacy) or 5-tuple (with kp,kd)
        return cfg if len(cfg) == 5 else (cfg[0], cfg[1], cfg[2], 32.0, 1.5)

    def _eval(f, h, k, kp, kd, n):
        r = crawl_gait_rollout(gene, steps=n, freq=f, hip_amp=h, knee_amp=k, kp=kp, kd=kd, record_qpos=True,
                               as_shipped=as_shipped)
        return {"freq": f, "hip_amp": h, "knee_amp": k, "kp": kp, "kd": kd,
                "forward": round(float(r.get("forward", 0.0)), 3),
                "upright_frac": round(float(r.get("upright_frac", 0.0)), 3),
                "cadence": round(float(r.get("cadence", 0.0)), 2), "verdict": classify(r)}

    # Re-centre the lattice on THIS body's size-derived op-point, so the search explores the same SHAPE of gait
    # around the right centre instead of around one reference robot's absolute numbers (see default_gait_for).
    _dg = default_gait_for(gene)
    _fk, _sk = _dg["freq"] / 1.5, _dg["kp"] / 32.0
    best = None
    for cfg in grid:
        f, h, k, kp, kd = _norm(cfg)
        f, kp, kd = f * _fk, kp * _sk, kd * _sk
        cand = _eval(f, h, k, kp, kd, steps)
        if not cand["verdict"].startswith("CREDIBLE"):
            continue
        confirm = _eval(f, h, k, kp, kd, steps + 400)  # CONFIRM the credible walk survives a longer rollout
        if not confirm["verdict"].startswith("CREDIBLE"):
            continue
        cand["forward_confirm"] = confirm["forward"]
        if best is None or cand["forward"] > best["forward"]:
            best = cand
        if _norm(cfg) == _norm(grid[0]):               # the DEFAULT is robustly credible (the quad) -> done, cheap
            break
    if best is None:                                   # no robustly-credible scripted gait -> keep the default
        return {"freq": 1.5, "hip_amp": 0.9, "knee_amp": 1.0, "kp": 32.0, "kd": 1.5, "untuned": True,
                "verdict": "no robustly-credible open-loop crawl for this body (use learn_gait)"}
    if cache:
        md = dict(getattr(gene, "metadata", None) or {})
        md["gait_params"] = {kk: best[kk] for kk in ("freq", "hip_amp", "knee_amp", "kp", "kd")}
        gene.metadata = md
    return best


def _reset_to_rest(model, data) -> None:
    """Reset to the body's BAKED REST STANCE (the ``<keyframe name="rest">`` the compiler emits from
    metadata['rest_pose']) if it has one, else to qpos0. mj_resetData alone resets to qpos0 (all joints 0),
    which spawned a rest-posed body — e.g. a SPIDER whose legs are bent DOWN in its rest pose — with legs
    STRAIGHT OUT (horizontal) so it collapsed to the ground. Honoring the keyframe makes it spawn standing."""
    import mujoco
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "rest")
    if kid >= 0:
        mujoco.mj_resetDataKeyframe(model, data, kid)
    else:
        mujoco.mj_resetData(model, data)


# The canonical fanned template is the body whose op-point (freq 1.5, kp 32, kd 1.5) was hand-tuned. MEASURED:
# mean per-leg chain 0.4406 m, 3.474 kg ungrounded. These are a REFERENCE POINT for a scaling law, not a table.
_GAIT_REF_LEG_M, _GAIT_REF_MASS_KG = 0.4406, 3.474


def default_gait_for(gene) -> dict:
    """The open-loop crawl op-point THIS body should start from, derived from its own size.

    freq/kp/kd used to be constants -- one body's tuned numbers applied to every robot ever built. That is fine
    while every body is the same size and silently wrong the moment they are not: giving limbs real proportions
    (short hip + two long links) moved bodies off that operating point and 12 locomotion tests went red at once,
    with a composed quadruped scoring 0.000 under a gait fitted to a different robot.

    DYNAMIC SIMILARITY (Alexander's Froude number, Fr = v^2/gL) says geometrically similar legged bodies move
    alike at equal Fr, so stride frequency scales as sqrt(g/L): a LONGER leg wants a SLOWER stride. Verified
    against a 300-point offline sweep before adopting it -- the law predicts the horse's best swept cadence of
    1.25 Hz to within 0.02, and pushes the short-legged hexapod up toward its measured 2.0. Stiffness tracks
    mass (the GenLoco kp-proportional-to-mass result), since a heavier body needs more torque to hold a pose.

    This replaces five op-points I had hard-coded from sweeping two named animals -- a lookup table that would
    have gone stale on the next unusual body. A law generalizes; a table does not.
    """
    import re
    from collections import defaultdict

    chains: dict[str, float] = defaultdict(float)
    for s in getattr(gene, "segments", []):
        m = re.match(r"((?:(?:front|hind)_)?leg\d*(?:_[lr])?)_\d+$", (s.name or "").lower())
        if m:
            chains[m.group(1)] += float(getattr(s, "length_m", 0.0) or 0.0)
    leg = (sum(chains.values()) / len(chains)) if chains else _GAIT_REF_LEG_M
    mass = sum(float(getattr(s, "mass_kg", 0.0) or 0.0) for s in getattr(gene, "segments", [])) or _GAIT_REF_MASS_KG
    # DEADBAND: a body within ~15% of the reference keeps the reference's PROVEN op-point untouched. The law is
    # for bodies that genuinely differ in scale (a horse's 0.66 m leg, a hexapod's 0.32 m); nudging a
    # near-reference body off a hand-verified operating point buys nothing and costs real verdicts -- measured,
    # an un-deadbanded version flipped one design-bench animal from credible to not, taking verdict@1 0.45 ->
    # 0.40. Same instinct as the tuner's short-circuit: never churn a default that already works.
    _r = max(leg, 1e-3) / _GAIT_REF_LEG_M
    freq = 1.5 if 0.85 <= _r <= 1.18 else 1.5 * (1.0 / _r) ** 0.5
    # Stiffness scales UP with mass but never DOWN. Two reasons, one physical and one about our own data:
    # a heavier body needs more torque to hold a pose, but a lighter one does not need LESS to stand -- it just
    # draws less -- and the failure modes are asymmetric, since an over-stiff leg still holds its pose while an
    # under-stiff one sags into a CROUCH. And an UNGROUNDED gene's mass is a placeholder, not a measurement, so
    # scaling down from it means scaling by a fiction. Measured: the two-sided version put kp at 28.7 for a
    # composed dog and took the design-bench animal family from partly-credible to verdict@1 = 0.0.
    stiff = max(1.0, (mass / _GAIT_REF_MASS_KG) ** 0.7)
    return {"freq": round(min(3.0, max(0.6, freq)), 3), "hip_amp": 0.9, "knee_amp": 1.0,
            "kp": round(min(400.0, max(20.0, 32.0 * stiff)), 2),
            "kd": round(min(18.0, max(1.0, 1.5 * stiff)), 3)}


def _foot_geom_id(model, data, tip_body: int):
    """The geom that IS the foot: the lowest-riding geom on the leg's tip body, resolved ONCE at rest so the
    same physical point is tracked across a probe.

    Chosen over the tip body's frame ORIGIN because the origin is not the foot and measurably is not: a
    revolute joint's anchor frequently coincides with the frame origin of the body it drives, in which case
    rotating that joint moves ``xpos[tip_body]`` by exactly zero. MEASURED on a real Menagerie Go2 -- probing
    ``FL_calf_joint`` by +-0.3 rad moved the tip body's origin (+0.0000, +0.0000, +0.0000) m while the foot
    geom on that same body swept 0.041 m vertically. Anything that ranks joints by their effect on the foot
    and reads the origin is reading a column of zeros."""
    gs = [gi for gi in range(int(model.ngeom)) if int(model.geom_bodyid[gi]) == int(tip_body)]
    if not gs:
        return None
    return min(gs, key=lambda gi: float(data.geom_xpos[gi][2]))


def lift_joint_for_leg(model, data, qadr, act_u, leg, hip_tok: int, *, delta: float = 0.3):
    """WHICH JOINT ON THIS LEG ACTUALLY LIFTS THE FOOT -- by measured kinematic role, not by depth index.

    THE DEFECT THIS REPLACES. The rule was ``knee_k = stride[-1]``: take the DEEPEST fore-aft joint. On a
    two-link animal leg (abduction + hip + knee) that is the knee and it is right, because after the hip is
    spoken for there is exactly ONE fore-aft joint left and no choice is being made at all. On a three-joint
    humanoid leg (hip-pitch + knee + ankle-pitch) the deepest fore-aft joint is the ANKLE PITCH, so the gait
    drove the ankle and left the KNEE frozen at its PD default. MEASURED on a real Menagerie Unitree G1: the
    crawl actuated 4 of 29 DOF and held 25 rigid -- both knees, both hip-rolls (its only lateral-balance
    authority) and both ankle-rolls -- which is visible in the render as legs that stay rigid poles through
    the whole fall.

    THE RULE. Among the leg's fore-aft (stride/lift) joints, the hip is already committed to striding, so the
    lift joint is whichever of the REMAINING fore-aft joints has the most FOOT-RAISE AUTHORITY: perturb it
    +-``delta`` rad off the rest pose and take the best vertical excursion of the foot contact point, per
    radian. Ties break toward the deeper joint, so the result is deterministic. Abduction joints are not
    candidates -- the crawl deliberately holds them for lateral balance ("hips stride fore-aft; knee lifts;
    abduction held") and on a fanned quad the abduction has MORE vertical authority than the knee, so a rule
    that scored every joint would hand the gait the stance width and roll the body over.

    THE BLAST RADIUS IS STRUCTURAL, NOT INCIDENTAL. With one candidate the pick is forced, so this returns the
    same token the depth rule did, byte for byte. Swept over the legged MuJoCo Menagerie: all EIGHT quadrupeds
    (Go2, Go1, A1, ANYmal B, ANYmal C, Spot, Barkour v0, Barkour vB) have exactly one fore-aft candidate per
    leg and are untouched; the NINE bipeds/humanoids (G1, H1, Talos, Cassie, Booster T1, Fourier N1, Berkeley
    Humanoid, Adam Lite, OP3) have two or three, and the pick MOVES on five of the seven measured -- G1, H1 and
    OP3 to the knee, Booster T1, Fourier N1 and Adam Lite to the shank/shin, Talos to leg_4 (its knee).

    IT DOES NOT ALWAYS MOVE, AND THAT IS THE POINT OF MEASURING RATHER THAN RENAMING. On Cassie the distal
    ``tarsus`` wins on its merits (0.389 m/rad of foot raise against the knee's 0.204) -- Cassie's foot hangs
    off a four-bar and the tarsus is the segment that carries it, so the depth rule happened to be right there.
    Berkeley Humanoid keeps its ankle too, but only 1.23x over its knee (0.069 vs 0.056), which is close enough
    that it should be re-examined if that body ever matters.

    THIS IS NOT A BIPED WALK FIX and must not be sold as one. A counterfactual sweep (729 operating points x 3
    arms) measured the true-knee pick at best alive 1174 steps against the shipped ankle's 1018 -- +15%
    survival and still no walk. Re-measured end to end here at each body's own fitted operating point, the G1
    goes 450 -> 521 steps alive and the H1 642 -> 592, and BOTH still print CROUCH. It is here because a
    controller that holds a customer's knees rigid is wrong on its own terms.

    Returns ``(token, disclosure)``; ``disclosure`` is None when no choice was available."""
    import mujoco

    stride = list(leg.stride_tokens)
    depth_pick = (stride[-1] if len(stride) >= 2
                  else (leg.tokens[-1] if leg.tokens[-1] != stride[0] else stride[-1]))
    cands = [t for t in stride if t != hip_tok]
    if len(cands) < 2:
        # Nothing to choose between. One fore-aft joint below the hip -> it IS the lift joint; none at all
        # (a RADIAL spider/crab leg whose knee reads as world-x) -> the existing deepest-token fallback, which
        # is what raises that leg's foot. Both are exactly what the depth rule returned.
        return depth_pick, None
    fg = _foot_geom_id(model, data, int(leg.tip_body))

    def _foot_z() -> float:
        return float(data.geom_xpos[fg][2]) if fg is not None else float(data.xpos[int(leg.tip_body)][2])

    ranked = []
    for depth, t in enumerate(cands):
        qa = int(qadr[t]); q0 = float(data.qpos[qa]); z0 = _foot_z()
        raise_per_rad = -1e18
        for step in (delta, -delta):
            data.qpos[qa] = q0 + step; mujoco.mj_forward(model, data)
            raise_per_rad = max(raise_per_rad, (_foot_z() - z0) / abs(step))
        data.qpos[qa] = q0; mujoco.mj_forward(model, data)
        # The probe is UNCLAMPED by joint limits on purpose: it asks a geometric question -- is this joint's
        # axis placed so that turning it picks the foot up -- and clamping turns it into a question about
        # range of motion. Measured on the G1, clamping the knee to its 0.087 rad of negative travel while the
        # ankle keeps a full 0.3 rad shrinks the knee's per-radian score ~3.4x purely because the raise is
        # second-order in a small angle, and hands the pick straight back to the ankle.
        ranked.append((round(float(raise_per_rad), 6), depth, int(t)))
    ranked.sort(reverse=True)                                 # score first, then DEPTH -> a tie goes deeper
    pick = ranked[0][2]
    disclosure = {"picked": pick, "depth_rule_picked": int(depth_pick),
                  "changed": bool(pick != depth_pick),
                  "raise_per_rad": {int(t): s for (s, _d, t) in ranked}}
    return pick, disclosure



def lift_sign_for_leg(model, data, qadr, leg, lift_tok: int, *, delta: float = 0.3) -> float:
    """WHICH WAY THIS LEG'S LIFT JOINT TURNS TO RAISE THE FOOT: ``+1.0`` or ``-1.0``, measured.

    THE DEFECT. During swing the crawl added ``+knee_amp`` to the lift joint on every body and never asked which
    way that turns the leg. The stride already had its sign measured (``hip_sign``: "+stride swings the foot
    FORWARD on some bodies, BACK on others"); the lift's was assumed, and the assumption holds on one family only,
    the composed walkers, whose knees fold the foot up for a positive angle. MEASURED 2026-10-11 at the rest pose,
    foot height for +-0.3 rad on the lift joint: on every anatomy-compiled walker tried (the offline dog, cat,
    horse, crab and ant, the design schema's quadruped and hexapod) and on every Menagerie quadruped tried (Go2,
    Go1, A1, Spot, Barkour vB) a positive angle LOWERS the foot by 2 to 4 cm, and ANYmal C, whose knees point
    opposite ways front and rear, lowers two feet and raises two. On those bodies "swing" pressed the foot into
    the floor while it strode forward, so the leg meant to be in the air was the one pushing, and backwards: the
    quadrupeds found their way forward only because the probe could reverse the leg wave, and the hexapod, whose
    wave reversal is the identity (see the direction probe below), walked backwards (the schema's: -2.5 m).

    THE RULE. Perturb the lift joint by +-``delta`` off the rest pose and keep the direction that raises the
    foot's lowest point more. Unclamped by joint limits, for the reason ``lift_joint_for_leg`` gives. Where +
    already lifts (every composed walker), this returns 1.0 and the gait is unchanged.
    """
    import mujoco

    fg = _foot_geom_id(model, data, int(leg.tip_body))

    def _foot_z() -> float:
        return float(data.geom_xpos[fg][2]) if fg is not None else float(data.xpos[int(leg.tip_body)][2])

    qa = int(qadr[lift_tok]); q0 = float(data.qpos[qa]); z0 = _foot_z()
    rise = []
    for step in (delta, -delta):
        data.qpos[qa] = q0 + step; mujoco.mj_forward(model, data)
        rise.append(_foot_z() - z0)
    data.qpos[qa] = q0; mujoco.mj_forward(model, data)
    return 1.0 if rise[0] >= rise[1] else -1.0

#: A foot has LEFT THE GROUND once its lowest point is this far above the level it stands at. The crawl's original
#: 2 cm bar, kept on evidence rather than habit (2026-10-11: 332 traced crawl rollouts judged against CONTACT ground
#: truth, see ``gait_quality._MIN_SUPPORT``). On the 74 rollouts the step gate alone decides, 1.5 cm and 5% of the
#: leg's hip-to-tip-body length each accept the one genuinely stepping rollout 2 cm refuses (a deliberately softened
#: hexapod whose flights mostly peak between 1 and 2 cm) and nothing else 2 cm refuses; 2.5 cm refuses five genuine
#: steppers. A scale-relative bar would have nothing to correct: the clearance a genuinely stepping foot reaches does
#: not grow with leg length (median flight peak: the composed mouse, 0.12 m legs, 2.2 cm; the canonical template
#: 1.5 cm; the Menagerie quadrupeds 2.0 to 7.3 cm), and the smallest composed body that walks reads support 0.84
#: against the 0.25 gate at this bar.
_FOOT_CLEARANCE_M = 0.02
#: The level a foot stands at: this percentile of its own lowest-point height over the rollout, never above the
#: floor. See :class:`_FootClearance` for why it is not simply the floor.
_STANCE_PERCENTILE = 5.0
#: A foot is LOADED while the floor pushes on it with at least this share of the body's weight. It is the bar the
#: 2026-12-08 contact audit used, so the skid it measured and the skid this module measures are the same quantity.
_LOADED_WEIGHT_FRAC = 0.005
#: Below this much travel a skid share is not a number worth reporting (it divides by the travel).
_SKID_MIN_TRAVEL_M = 0.05
#: The skid is sampled every this many seconds of physics (every 4th step at the 2 ms step), not every step: it
#: is an integral over stances that last 0.1 to 0.5 s, and sampling every step cost a crawl rollout half again its
#: run time. See :meth:`_FootClearance.note_skid` for the agreement measured at this rate.
_SKID_SAMPLE_S = 0.008
#: A spell in which the floor carries none of the body counts as a FLIGHT once it lasts this long. A shorter gap is
#: contact chatter at a touchdown, not the body in the air. 20 ms is the bar the 2026-12-08 contact audit used for
#: one foot's flights. See :meth:`_FootClearance.timing_disclosure`.
_MIN_FLIGHT_S = 0.02


def _lowest_point_plan(model, idx):
    """Group geom indices ``idx`` by how their lowest point is computed and copy out everything static, once, so
    the per-step read is a handful of vector operations (it runs every physics step of every rollout that counts
    steps). Returns ``[(kind, positions into idx, geom ids, sizes, aabb), ...]``, where ``aabb`` is ``(centres or
    None, half-sizes)`` of the local bounding boxes for the box kind and None for the others."""
    import mujoco
    import numpy as np

    G = mujoco.mjtGeom
    idx = np.asarray(idx, dtype=int)
    kind_of = {int(G.mjGEOM_SPHERE): "sphere", int(G.mjGEOM_CAPSULE): "capsule",
               int(G.mjGEOM_CYLINDER): "cylinder", int(G.mjGEOM_ELLIPSOID): "ellipsoid"}
    kinds = np.array([kind_of.get(int(model.geom_type[g]), "box") for g in idx], dtype=object)
    plan = []
    for k in ("sphere", "capsule", "cylinder", "ellipsoid", "box"):
        pos = np.flatnonzero(kinds == k)
        if len(pos):
            g = idx[pos]
            aabb = np.array(model.geom_aabb[g], dtype=float) if k == "box" else None
            if aabb is not None:                             # a box's own frame centres it: skip adding zeros
                aabb = (aabb[:, :3] if np.any(aabb[:, :3]) else None, aabb[:, 3:])
            plan.append((k, pos, g, np.array(model.geom_size[g], dtype=float), aabb))
    return plan


def _lowest_points(model, data, idx, plan):
    """World z of the LOWEST SURFACE POINT of each geom in ``idx`` at the current pose: exact for spheres,
    capsules, cylinders, ellipsoids and boxes at any tilt; a mesh (or any other type) uses its tight local bounding
    box, whose lowest corner can only sit at or below the real surface. ``plan`` is ``_lowest_point_plan(model,
    idx)``. Row 2 of a geom's rotation (``geom_xmat[:, 6:9]``) is the world z component of its local x, y, z axes,
    so the downward reach along local axis k is ``|R[2, k]|`` times the extent along it."""
    import numpy as np

    low = np.empty(len(idx))
    for kind, pos, g, s, aabb in plan:
        z = data.geom_xpos[g, 2]
        if kind == "sphere":
            v = z - s[:, 0]
        elif kind == "capsule":                              # segment along local z, half-length s1, radius s0
            v = z - np.abs(data.geom_xmat[g, 8]) * s[:, 1] - s[:, 0]
        elif kind == "cylinder":                             # the lowest point is on the rim of the lower disc
            c = data.geom_xmat[g, 8]
            v = z - np.abs(c) * s[:, 1] - s[:, 0] * np.sqrt(np.clip(1.0 - c * c, 0.0, 1.0))
        elif kind == "ellipsoid":
            v = z - np.sqrt(np.sum((data.geom_xmat[g, 6:9] * s) ** 2, axis=1))
        else:                                                # box (exact), mesh and the rest (local AABB)
            r = data.geom_xmat[g, 6:9]
            centre, half = aabb
            if centre is None:
                v = z - np.sum(np.abs(r) * half, axis=1)
            else:                                            # a mesh's box need not be centred on its frame
                v = z + np.sum(r * centre, axis=1) - np.sum(np.abs(r) * half, axis=1)
        low[pos] = v
    return low


class _FootClearance:
    """WHERE EACH FOOT IS, AS FOOT CLEARANCE: one foot per leg, its lowest point, measured from where it stands.
    The step counter (``cadence``) and its stepping-support companion (``support_frac``) of every rollout that
    ``gait_quality.classify`` judges are read off this: the crawl, the recipe/CPG rollout, and the harness that
    verifies an exported control program (``gene_build._run_exported_controller``).

    THE DEFECT THIS REPLACES (measured 2026-10-10/11). A "foot" was any geom whose CENTRE sat within 5 cm of the
    lowest geom centre at the SPAWN pose, and it was lifted once that centre rose 2 cm above its spawn height.
      * DECORATION. On a composed quadruped that set was three geoms per leg, two of them visual-only (a shin
        collar and a foot boot): 8 of the canonical template's 12 "feet". Collars ride up whenever a knee bends,
        so the template driven with its knees LOCKED read CREDIBLE WALK at 6000 steps on 13.42 lifts/s while, by
        its floor contacts, its flights barely cleared the floor (median peak 0.3 to 0.6 cm).
      * CENTRES. An imported twin draws each link as one capsule from joint to tip, so its foot geom is the whole
        shank and the centre sits mid-shin. The A1 twin at its native's operating point read SLIDE (0.08 lifts/s,
        support 0.003) while every one of its legs stepped, its flights carrying 63 to 93% of the body's travel.
      * THE SPAWN REFERENCE. A body dropped from higher needed a bigger lift: the native Go2 spawned 32.2 mm
        higher, same controller, went from 20.33 to 8.75 lifts/s and support 0.843 to 0.366.
    The recipe rollout also set its upright bar from this count (``upright_height_ratio``), so a composed
    quadruped with 12 to 16 "feet" was held to the octopod's 0.50 instead of a quadruped's 0.70.

    THE MEASUREMENT.
      * ONE FOOT PER LEG, over the appendage map's legs: the lowest point of that leg's geoms that can touch the
        floor. A long shank capsule's far end counts; a visual-only geom never does.
      * THE LOWEST POINT, not the centre: see :func:`_lowest_points`.
      * FROM WHERE THE FOOT STANDS, not where it spawned: the lower of the floor and the foot's own
        ``_STANCE_PERCENTILE`` height over the rollout. Not the floor alone, because a soft contact lets a loaded
        foot sink: the Menagerie quadrupeds' feet stand 1.2 to 2.2 cm INTO the floor while they walk (the composed
        bodies' 0.3 to 0.8 cm), so measured from the floor plane their feet had to rise 3.2 to 4.2 cm to count.
        The cap at the floor keeps a foot that never comes down (a leg held up, a body on its belly) reading as up
        rather than as standing in the air. Judged against contact ground truth on the 74 rollouts the step gate
        alone decides, the three references refuse 1 (this one), 3 (the floor) and 8 (the spawn pose) of the 23
        rollouts in which every leg genuinely steps.
    A foot is DOWN while it is within ``_FOOT_CLEARANCE_M`` of that level.

    WHAT CLEARANCE DOES NOT MEASURE IS PROGRESS. A foot that clears 2 cm and comes back down where it took off has
    stepped by this measure. The same ground truth found gaits the product's search called credible whose feet
    hopped while the body slid forward on them (the native Go2 at the point its seed-101 search found: every leg's
    flights carried its foot backwards), and no clearance threshold tried, 0.5 to 4 cm or 2.5 to 10% of leg
    length, separated those from walks. Those were measured before the crawl's swing stopped pressing the foot down
    (51c2e9a) and did not reproduce when re-measured on 2026-12-08. See ``gait_quality._MIN_SUPPORT``.

    SO THE SKID IS MEASURED DIRECTLY (:meth:`note_skid`): how far each foot's own material slides along the floor
    while the floor carries it, as a share of the body's travel. A planted foot rolls or pivots about its contact
    and its material there does not move; a skating one moves. ``gait_quality.classify`` refuses a walk on it
    (``_MAX_FOOT_SKID``), because the 2026-12-08 re-measurement found new skaters that every other gate passes.

    A body with no legs in the map keeps one foot per floor-touching geom within 5 cm of its lowest point, which
    is the old rule's shape on the new measurement."""

    def __init__(self, model, data, legs, act_u):
        import mujoco
        import numpy as np

        n = int(model.ngeom)
        body = [int(model.geom_bodyid[g]) for g in range(n)]
        planes = [g for g in range(n) if body[g] == 0 and int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE)
                  and float(data.geom_xmat[g][8]) > 0.99]     # upward-facing world planes

        def touches_floor(g):
            ct, ca = int(model.geom_contype[g]), int(model.geom_conaffinity[g])
            if not planes:
                return bool(ct or ca)
            return any((ct & int(model.geom_conaffinity[p])) or (ca & int(model.geom_contype[p])) for p in planes)

        cand = {g for g in range(n) if body[g] != 0 and touches_floor(g)}
        for i in range(int(model.npair)):                      # an explicit <pair> with the floor counts too
            g1, g2 = int(model.pair_geom1[i]), int(model.pair_geom2[i])
            for a, b in ((g1, g2), (g2, g1)):
                if a in planes and body[b] != 0:
                    cand.add(b)
        cand = sorted(cand)
        groups = []
        for lg in legs:
            root = int(model.jnt_bodyid[int(model.actuator_trnid[int(act_u[lg.tokens[0]]), 0])])
            sub = {root}
            for b in range(root + 1, int(model.nbody)):        # MuJoCo numbers every body after its parent
                if int(model.body_parentid[b]) in sub:
                    sub.add(b)
            gs = [g for g in cand if body[g] in sub]
            if gs:
                groups.append(gs)
        if not groups:
            pool = np.asarray(cand or [g for g in range(n) if body[g] != 0], dtype=int)
            if len(pool):
                low0 = _lowest_points(model, data, pool, _lowest_point_plan(model, pool))
                groups = [[int(g)] for g, z in zip(pool, low0) if z < float(low0.min()) + 0.05]
        self.n = len(groups)
        self._idx = np.asarray([g for gs in groups for g in gs], dtype=int)
        self._starts = np.cumsum([0] + [len(gs) for gs in groups[:-1]]).astype(int)
        self._plan = _lowest_point_plan(model, self._idx)
        self._model = model
        # THE FLOOR it stands on: the highest upward-facing world plane not above its feet at rest (5 cm of slack
        # for a keyframe that spawns its feet in the floor).
        rest = float(self.heights(data).min()) if self.n else 0.0
        under = [float(data.geom_xpos[p][2]) for p in planes if float(data.geom_xpos[p][2]) <= rest + 0.05]
        self.floor = max(under) if under else None
        # FOR THE SKID (see note_skid): which foot each floor-touching geom belongs to, which geoms are the floor,
        # and the force a foot must carry to count as loaded.
        self._leg_of = np.full(n, -1, dtype=int)
        for li, gs in enumerate(groups):
            self._leg_of[np.asarray(gs, dtype=int)] = li
        self._is_floor = np.zeros(n, dtype=bool)
        self._is_floor[np.asarray(planes, dtype=int)] = True
        self._geom_body = np.asarray(model.geom_bodyid, dtype=int)
        self._root = np.asarray(model.body_rootid, dtype=int)
        _g = float(np.linalg.norm(model.opt.gravity)) or 9.81
        self._loaded_n = _LOADED_WEIGHT_FRAC * float(np.sum(model.body_mass)) * _g
        self._trunk_xy: list = []                            # per sample, where the trunk is after its step
        self._skid_at: list = []                             # (sample index, per-foot skid velocity) while loaded
        self._dt = None                                      # the physics time one sample stands for
        self._every = None                                   # physics steps per sample
        self._tick = 0
        self._f6 = np.zeros(6)
        # FOR THE GAIT'S TIMING (see timing_disclosure): which geoms are the robot's (the trees its feet hang
        # from), so a scene object resting on the floor is never read as the body standing on it.
        roots = sorted({int(self._root[self._geom_body[int(g)]]) for gs in groups for g in gs})
        self._is_robot = np.isin(self._root[self._geom_body], roots)
        self._z: list = []                                   # per sample, the trunk's height after its step
        self._on_n = np.zeros(self.n)                        # per foot, samples in which the floor carried it
        self._air_n = 0                                      # samples inside flights (see _MIN_FLIGHT_S)
        self._flights = 0
        self._spell = 0                                      # samples in the airborne spell now open

    def heights(self, data):
        """Per foot, the world z of its lowest point now."""
        import numpy as np
        if not self.n:
            return np.zeros(0)
        return np.minimum.reduceat(_lowest_points(self._model, data, self._idx, self._plan), self._starts)

    def levels(self, h):
        """Per foot, the level it stands at over the per-step heights ``h`` (rows = steps)."""
        import numpy as np
        level = np.percentile(h, _STANCE_PERCENTILE, axis=0)
        if self.floor is not None:
            level = np.minimum(level, self.floor)
        return level

    def count(self, h):
        """``(lifts, support_steps)`` from per-step foot heights ``h`` (rows = steps, row 0 = the state the first
        step starts from). A lift is a foot going from down to up; a support step is one with SOME feet down and
        SOME up, counted on rows 1.. as the rollouts always counted them."""
        import numpy as np
        if h.ndim != 2 or h.shape[1] == 0 or len(h) < 2:
            return 0, 0
        down = h < self.levels(h) + _FOOT_CLEARANCE_M
        n_down = down[1:].sum(axis=1)
        return int(np.sum(down[:-1] & ~down[1:])), int(np.sum((n_down > 0) & (n_down < h.shape[1])))

    def begin_skid(self) -> None:
        """Start a new rollout's skid record. One instance can serve several rollouts (the crawl runs its four
        direction/frequency probes and then the walk through the same one), and a skid is a property of ONE
        rollout: measured, leaving the probes in read the long-legged quad's fitted crawl at 0.67 to 0.91 of its
        travel against 1.14 to 1.28 for the walk alone."""
        self._trunk_xy = []
        self._skid_at = []
        self._tick = 0
        self._every = None
        self._z = []
        self._on_n = self._on_n * 0.0
        self._air_n = self._flights = self._spell = 0

    def note_skid(self, data, dt: float, x: float, y: float, z: float | None = None) -> None:
        """Note one physics step for the SKID: where the trunk is after it (``x``, ``y``), and for each foot the
        floor loads, the velocity of the foot's own material at its floor contacts (force-weighted, tangent to the
        floor). Call :meth:`begin_skid` before the rollout's first step and this right after every ``mj_step``;
        :meth:`skid_disclosure` reads the result.

        The material velocity, not the motion of the lowest point. On a flat foot rocking from heel to toe the
        lowest point jumps the length of the foot while no material slides, and the 2026-12-08 audit read exactly
        that as skating until it switched to the contact's own velocity.

        The velocity AFTER the step's contact solve. After ``mj_step`` the contacts, their forces and the kinematics
        describe the state the step started from, ``qvel`` the state it ended in, and ``cvel`` still the start.
        The start-of-step velocity is the foot's speed before friction acted on it, so part of every touchdown's
        landing speed reads as a slide: measured on six fitted crawls, it reads 14 to 31% more skid than the solved
        velocity, enough to carry the crab's dragged pair from 0.46 of its travel to 0.53, over the verdict's bar.
        So ``cvel`` is recomputed from the solved ``qvel`` on the step's own kinematics (that is the contact
        Jacobian times the solved ``qvel``, which is what the audit integrated) and put back afterwards.

        SAMPLED every ``_SKID_SAMPLE_S``. Against the audit's every-step integral on the 42 points the product fit
        adopted on the corpus bodies (212 feet): per-foot difference median 0.002 of the travel, p90 0.009, worst
        0.08. MEASUREMENT ONLY: ``qpos``, ``qvel``, controls and warm start are never touched, and ``mj_step``
        recomputes every derived quantity before it reads one; the same 42 rollouts run with and without it report
        the same travel, cadence and support to the last digit, and ``tests/test_foot_skid.py`` pins the trace.

        The same samples feed the gait's TIMING (``z``, the trunk's height, is optional and only feeds
        ``stand_height_m``): which feet the floor carries, and whether it carries any of the body at all. See
        :meth:`timing_disclosure`."""
        tick = self._tick
        self._tick = tick + 1
        every = self._every
        if every is None:
            every = self._every = max(1, round(_SKID_SAMPLE_S / float(dt)))
            self._dt = float(dt) * every
        if tick % every:
            return
        import mujoco
        import numpy as np
        self._trunk_xy.append((float(x), float(y)))
        if z is not None:
            self._z.append(float(z))
        if not self.n:
            return
        nc = int(data.ncon)
        if not nc:
            self._note_air(True)
            return
        con = data.contact
        g1, g2 = con.geom1, con.geom2
        f1, f2 = self._is_floor[g1], self._is_floor[g2]
        foot_geom = np.where(f1, g2, g1)
        # EVERY contact between the robot and the floor, feet or not: a body resting on its belly is not in the air.
        touch = np.flatnonzero((f1 != f2) & self._is_robot[foot_geom])
        m, f6 = self._model, self._f6
        fn_all = np.empty(touch.size)
        for j in range(touch.size):
            mujoco.mj_contactForce(m, data, int(touch[j]), f6)
            fn_all[j] = f6[0]
        self._note_air(float(fn_all.sum()) <= self._loaded_n)
        leg = self._leg_of[foot_geom]
        on_leg = leg[touch] >= 0                             # every foot geom is the robot's, so this is exactly
        sel = touch[on_leg]                                  # the set (and order) the skid always read
        if not sel.size:
            return
        fn = fn_all[on_leg]
        lg = leg[sel]
        F = np.bincount(lg, weights=fn, minlength=self.n)
        on = F > self._loaded_n
        self._on_n += on
        if not on.any():
            return
        saved_cvel, saved_cdof_dot = data.cvel.copy(), data.cdof_dot.copy()
        mujoco.mj_comVel(m, data)
        b = self._geom_body[foot_geom[sel]]
        cv = data.cvel[b]                                    # [angular; linear] at the tree's COM, world axes
        data.cvel[:] = saved_cvel
        data.cdof_dot[:] = saved_cdof_dot
        r = con.pos[sel] - data.subtree_com[self._root[b]]
        vx = cv[:, 3] + cv[:, 1] * r[:, 2] - cv[:, 2] * r[:, 1]
        vy = cv[:, 4] + cv[:, 2] * r[:, 0] - cv[:, 0] * r[:, 2]
        vz = cv[:, 5] + cv[:, 0] * r[:, 1] - cv[:, 1] * r[:, 0]
        nrm = con.frame[sel, :3]
        vn = vx * nrm[:, 0] + vy * nrm[:, 1] + vz * nrm[:, 2]
        v = np.zeros((self.n, 2))
        v[:, 0] = np.bincount(lg, weights=fn * (vx - vn * nrm[:, 0]), minlength=self.n)
        v[:, 1] = np.bincount(lg, weights=fn * (vy - vn * nrm[:, 1]), minlength=self.n)
        v[on] /= F[on, None]
        v[~on] = 0.0
        self._skid_at.append((len(self._trunk_xy) - 1, v))

    def skid_disclosure(self) -> dict:
        """``{"foot_skid": [...], "foot_skid_max": s}``: per foot, how far its material slid ALONG the body's
        travel while the floor carried it, as a share of that travel (+ = dragged forward, - = pushed back), and
        the largest of them by size. ``{}`` for a body that did not travel.

        ALONG THE TRAVEL AT EACH MOMENT: each step's skid is projected on the direction the trunk is moving then
        (its displacement over the half second around that step), and so is each step of travel. A body that
        wanders is not charged with slides across a heading it no longer holds: measured on the wolf's fitted
        crawl, whose path is 2.5 m for 1.8 m net, projecting the whole run onto the net direction reads its front
        feet at 0.23 and 0.19 of the travel against 0.06 and 0.07 moment by moment. This is the audit's own
        projection, so its thresholds carry over unchanged."""
        import numpy as np
        T = len(self._trunk_xy)
        if T < 2 or not self.n or self._dt is None:
            return {}
        P = np.asarray(self._trunk_xy, dtype=float)
        net = P[-1] - P[0]
        nn = float(np.linalg.norm(net))
        fallback = net / nn if nn > 1e-9 else np.array([1.0, 0.0])
        w = max(1, round(0.25 / self._dt))
        ix = np.arange(T)
        D = P[np.clip(ix + w, 0, T - 1)] - P[np.clip(ix - w, 0, T - 1)]
        nD = np.linalg.norm(D, axis=1, keepdims=True)
        D = np.where(nD > 1e-9, D / np.maximum(nD, 1e-12), fallback)
        travel = float(np.sum((P[1:] - P[:-1]) * D[:-1]))
        if travel < _SKID_MIN_TRAVEL_M:
            return {}
        if self._skid_at:
            at = np.fromiter((t for t, _ in self._skid_at), dtype=int, count=len(self._skid_at))
            V = np.stack([v for _, v in self._skid_at])      # (loaded steps, feet, 2)
            slid = np.einsum("tfk,tk->f", V, D[at])
        else:
            slid = np.zeros(self.n)
        s = slid * self._dt / travel
        return {"foot_skid": [round(float(x), 3) for x in s], "foot_skid_max": round(float(np.max(np.abs(s))), 3)}

    def _note_air(self, air: bool) -> None:
        if air:
            self._spell += 1
            return
        self._close_spell()

    def _close_spell(self) -> None:
        if self._spell and self._spell * self._dt >= _MIN_FLIGHT_S - 1e-9:
            self._flights += 1
            self._air_n += self._spell
        self._spell = 0

    def timing_disclosure(self) -> dict:
        """THE GAIT'S TIMING, from the floor's contact forces: what tells a walk from a run, which travel, cadence
        and the skid cannot. ``{}`` before two samples, or for a body with no feet.

        * ``foot_duty``: per foot, the share of the rollout the floor carried it (loaded as for the skid), and
          ``duty_mean`` their mean. A walk keeps each foot down for more than half its stride, a run for less.
        * ``airborne_frac``: the share of the rollout spent in FLIGHT, spells of at least ``_MIN_FLIGHT_S`` in
          which the floor carried none of the body (feet, trunk or anything else of the robot's), and
          ``flights_per_s``: how many such spells began per second. A run leaves the ground every stride; one
          jump, or a fall off a ledge, does not make a gait.
        * ``stand_height_m``: the trunk's median height above the floor, when the caller passed it. With the
          rollout's ``speed`` it gives the Froude number ``speed^2 / (g * stand_height_m)``, the speed measure
          that puts a mouse and a horse on one scale (animals change from walking to running near 0.5).

        MEASUREMENT ONLY, read off the samples the skid already takes, so it changes no trajectory."""
        import numpy as np
        S = len(self._trunk_xy)
        if S < 2 or not self.n or self._dt is None:
            return {}
        self._close_spell()                                  # a flight still open at the end counts if long enough
        duty = self._on_n / S
        out = {"foot_duty": [round(float(x), 3) for x in duty], "duty_mean": round(float(np.mean(duty)), 3),
               "airborne_frac": round(self._air_n / S, 3),
               "flights_per_s": round(self._flights / (S * self._dt), 2)}
        if self._z and self.floor is not None:
            out["stand_height_m"] = round(float(np.median(self._z)) - float(self.floor), 3)
        return out


class _Inversion:
    """DID THE BODY GO UPSIDE DOWN, counted per physics step. The same three rollouts that read their feet off
    :class:`_FootClearance` (the crawl, the recipe/CPG rollout, the exported-controller harness) feed it, and all
    three now refuse ``survived`` to a body it saw go over.

    THE DEFECT (measured 2026-10-11, through MCP). All three called a rollout survived when the trunk never fell
    below half its standing height and ended above 0.6 of it. That is a height test, and a body lying on its back
    can pass it: the composed inspection quadruped, given a 2 kg payload box on its top by ``edit_robot`` and run at
    the gait fitted before the edit, rears over backwards at step 4080 of 6000 and lies there, propped on the box at
    0.70 to 0.79 of its standing height. Verify printed ``survived: true`` and "LURCHES (pitch 59 / roll 180 deg
    sustained ...)". Everything that reads ``survived`` without the trace believed it, and several gate on it and
    height alone: the certificate's frozen-policy DR sweep and budget probe (MEASURED: a draw of the design
    schema's quadruped that went over its front at step 421 of 500 counted as a credible pass), the stance repair,
    the task evaluator's crawl fallback (MEASURED: it scored the customer-ingest test fixture 1.81 m of walking for
    a crawl that spent 11% of its 1200 steps upside down, so the ingest withheld the template offer), the
    demonstration amplifier.

    Upside down = ``upr`` (the cosine of the tilt, which every one of these loops already computes for its upright
    count) below zero; see ``gait_quality._INVERTED_TILT``. MEASUREMENT ONLY: nothing here reaches the controller or
    ends the episode, so every trajectory and every other number is byte-identical (measured on 400 crawl and 96
    recipe rollouts, each run under the old and the new code: the same trace, byte for byte). The run is NOT cut at
    the flip, unlike a height fall, so the recorded trace still shows the body on its back and ``classify`` can say
    for how long. A body that never goes over pays one float comparison per step (``note`` runs only on inverted
    steps) and gets exactly the dict it always got, key for key; one that does gets ``survived: false`` and the
    five keys of :meth:`disclose`, the last of which is what the height test alone would have said: the gait SEARCH
    still ranks by that one, see ``gait_search.evaluate_gait`` for the measurement that kept it there."""

    __slots__ = ("at", "n", "upr_min", "over")

    def __init__(self):
        self.at = None          # the first physics step it was past 90 deg of tilt
        self.n = 0              # how many steps it spent there
        self.upr_min = 1.0      # cos of the largest tilt; every step past 90 is noted, so this is the run's maximum
        self.over = None        # which way it went over, read at the first such step

    def note(self, t: int, q, upr: float) -> None:
        """One step with ``upr < 0``. ``q`` is the base quaternion (w, x, y, z) at that step."""
        if self.at is None:
            from virturoid.services.gait_quality import flip_direction
            self.at = int(t)
            self.over = flip_direction(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        self.n += 1
        if upr < self.upr_min:
            self.upr_min = float(upr)

    def disclose(self, alive: int, survived_by_height: bool) -> dict:
        """``{}`` unless the body went over; then when, for what share of the ``alive`` steps every other rate in
        the result is normalised by, how far, which way, and the verdict of the height test alone."""
        import math
        if self.at is None:
            return {}
        return {"inverted_at_step": self.at, "inverted_frac": round(min(1.0, self.n / max(1, alive)), 3),
                "tilt_max_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, self.upr_min)))), 1),
                "flipped_over": self.over, "survived_by_height": bool(survived_by_height)}


def crawl_gait_rollout(gene, *, steps: int = 1500, freq: float | None = None, hip_amp: float | None = None,
                       knee_amp: float | None = None, duty: float = 0.25, kp: float | None = None,
                       kd: float | None = None, record_qpos: bool = False, frame_every: int = 5,
                       turn_bias: float = 0.0, steer_fn=None, return_control_plan: bool = False,
                       record_ctrl: bool = False, per_joint_gains: bool | str = False,
                       live_duty: bool = False, as_shipped: bool = False,
                       control_hz: float | None = None,
                       phase_lags: tuple[float, float] | None = None) -> dict:
    """STATICALLY-STABLE CRAWL gait for a WIDE-stance quadruped (open-loop, NO policy). Lifts ONE leg at a time
    (the 4 legs at quarter-cycle phases with a LOW-DUTY knee pulse) so 3 feet are ALWAYS planted -> the CoM stays
    inside the support triangle -> it CANNOT roll over. On a FANNED wide-stance body
    (``_generic_legged_graph(fan=True)``) this is the FIRST credible OPEN-LOOP quad walk (measured: survived 1500,
    ~1.0 m @ 0.34 m/s, upright roll ~8deg, tall height 0.83, support_frac 0.84) — where the diagonal TROT rolls
    over for want of active balance. Returns the SAME metrics dict as ``recipe_rollout_morph``. REQUIRES a wide
    stance: narrow feet make a thin support triangle that tips even under a crawl (see
    [[walking-breakthrough-abduction]]). Hip strides fore-aft (world-y); knee lifts; abduction (world-x) held.

    OPT-IN CONTROLLER CHANGES, all DEFAULT-OFF and byte-identical to the shipped gait when off. This
    function produces every credible walk the product has, and the bodies are co-tuned with its operating point
    ([[body-and-gait-are-co-tuned]]), so none may become the default without its own measured before/after.

    ``per_joint_gains`` — give each actuated DOF its OWN stiffness instead of one scalar ``kp`` for all of them.
      Today a joint carrying a head and a joint carrying a whole leg get identical gains; measured on the
      grounded authored bodies, :func:`recipe_gains` (the zero-rollout ``Kp = J_eff * wn^2`` law, already used by
      the recipe/CPG path) wants a spread of 5.8x (dog) / 8.6x (cheetah) / 9.4x (horse) between the stiffest and
      softest joint: at kp=32 the hips that carry a whole leg run at 0.49x (dog) to 0.20x (horse) of the
      stiffness the law asks for, while the knees run 1.8x (horse) to 2.8x (dog) TOO stiff.
        * ``"recipe"`` (or ``True``) — the ABSOLUTE law: ``kp_j = I_eff_j * wn^2``. Ignores the scalar ``kp``.
        * ``"scaled"`` — the recipe's SHAPE, anchored on the scalar ``kp`` (``kp_j = kp * r_j / median(r)``).
          This is the mode that COMPOSES with ``gait_flywheel.fit_gait_for_body``: that fit gives a body its own
          operating point but still hands every joint on it the same stiffness, so "scaled" keeps the fitted
          op-point and only redistributes it. ``"recipe"`` would discard the fitted ``kp`` outright.
      A control plan produced under per-joint gains is marked NON-exportable: the frozen target program carries a
      scalar ``kp``/``kd`` and cannot reproduce the rollout it would claim to describe (the vectors are attached
      as ``kp_per_joint``/``kd_per_joint`` for a future exporter that can).

    THE RESULT NOW CARRIES ITS COURSE (``path_m``, ``net_m``, ``straightness``, ``heading_dev_p95_deg``,
    ``heading_dev_max_deg``), integrated per physics step. ``forward`` is world-frame delta-x — the honest
    projection on the heading the body set out on — but two endpoints cannot tell a straight walk from a loop
    that happens to point part of itself down +x, and measured, one did not: a fitted operating point that walked
    a 2.2 m circle back past its own start line reported ``forward 1.582 m`` and was called a CREDIBLE WALK.

    ``cadence``, ``support_frac`` and ``n_feet`` are FOOT CLEARANCE, one foot per leg: a lift is a leg's lowest
    point rising 2 cm above the level that foot stands at (see :class:`_FootClearance`). They used to be geom
    CENTRES measured from the SPAWN pose, which counted a composed body's visual collars as feet and read an
    imported twin's shank capsule as a foot that never lifts. The fanned crawl's ``support_frac 0.84`` above was
    read that way; counted one foot per leg it is 0.36 (measured 2026-10-11 at 1200 steps).

    ``live_duty`` — make the ``duty`` argument actually reach the controller (see the note at the parameter
      defaults below: it is INERT today). ON, ``duty`` replaces the structurally-derived swing fraction. The
      >=10-leg stability cap still applies afterwards as a ``min``, so a centipede's duty is still bounded.

    ``phase_lags``: make the legs' relative timing a parameter instead of the fixed wave. ``(a, b)``: a leg
      runs ``a`` of a cycle behind the leg station behind it and ``b`` behind its partner on the other side. The
      wave is ``(1 - beta, 0.5)``, so a quadruped's crawl is ``(0.25, 0.5)``, byte-identical to ``None``; a trot
      is ``(0.5, 0.5)``, a pace ``(0, 0.5)``, a bound ``(0.5, 0)``, a pronk ``(0, 0)``, and a hexapod's tripod is
      ``(0.5, 0.5)``. Replaces the >=10-leg even spread as well. The crawl lifts one quadruped foot at a time, so
      under it a quadruped can leave the ground only by bouncing; a run or a hop needs other timing. The plan
      already carries each leg's phase, so ``as_shipped`` and the export run any pattern unchanged.

    ``as_shipped``: run THE CONTROLLER A PACKAGE SHIPS instead of this function's own target law. Off (the
      default), targets are recomputed every physics step and never clamped. On, every rollout here (the
      direction/frequency probe included) executes the exported ``GaitController`` source
      (``gene_build._CRAWL_CONTROLLER_SOURCE``) on the plan it would freeze, samples it every
      ``round(1 / (control_hz * dt))`` physics steps (``control_hz`` defaults to the export rate) and holds the
      target between samples, exactly as ``gene_build._run_exported_controller`` does. So the plan this returns
      is the program the export would ship, already measured the way the export measures it. No steering input:
      the shipped controller has none.
      MEASURED 2026-12-08 on 25 composed bodies at their own operating points (1200 steps): 22 are CREDIBLE WALK
      under the default law and 8 as shipped. Two differences account for all of it. The shipped controller
      clamps targets to the joint range, and about 5% of crawl targets (16% on the spider) ask a joint to go up
      to 1 rad past it: the default law's PD presses the joint into its stop there, the clamped program lets it
      go soft (unclamped, the export gets 11). And the export samples at 50 Hz: unclamped it gets 13 at 100 Hz
      and 22 at 500 Hz, where it reproduces the default law to the millimetre.

    TWO RESULT KEYS APPEAR ONLY WHEN THE BODY EARNS THEM, and both are disclosures of a decision this function
    used to take silently:
      * ``lift_joints`` — the leg's lift joint is NOT the deepest fore-aft joint (see
        :func:`lift_joint_for_leg`). Present on multi-jointed legs, i.e. bipeds/humanoids; absent on every
        quadruped, where the pick is forced.
      * ``direction_probe`` — the wave-REVERSAL arm of the direction/frequency probe was degenerate on this
        body, so it ran once and the freed rollouts went to a wider frequency ladder. Present on bipeds and on
        hexapods; absent on quadrupeds and octopods.
    A body that triggers neither gets exactly the dict it always got, key for key.

    ``survived`` IS FALSE FOR A BODY THAT WENT UPSIDE DOWN, and only then do ``inverted_at_step``,
    ``inverted_frac``, ``tilt_max_deg`` and ``flipped_over`` appear (see :class:`_Inversion`). It used to be
    height-only, and a body propped on its back by its own payload kept its trunk high enough to pass."""
    import math as _math

    import mujoco
    import numpy as np

    # per-body tuned gait params (freq/hip_amp/knee_amp) cached by tune_crawl_gait -> a hexapod/octopod gets its
    # own credible op-point while the quad keeps the proven default. An EXPLICIT kwarg always wins over the cache.
    _gp = (getattr(gene, "metadata", None) or {}).get("gait_params", {})
    # These constants stay the SHIPPED default deliberately. default_gait_for derives a body-specific op-point
    # and predicts swept optima well, but making it the default measurably costs verdicts: design-bench
    # verdict@1 went 0.45 -> 0.40 (animal family to 0/6) whether the derived stiffness moved up OR down. The
    # honest reading is that our composed bodies and this operating point are CO-TUNED -- the bodies were shaped
    # against 1.5/32 -- so any move off it, however well-motivated, breaks bodies that were leaning on it. The
    # law is therefore used where it can only help (re-centring the TUNER's search, which still adopts nothing
    # that is not a confirmed CREDIBLE walk) and not where it can silently regress a shipped robot.
    freq = float(_gp.get("freq", 1.5)) if freq is None else float(freq)
    hip_amp = float(_gp.get("hip_amp", 0.9)) if hip_amp is None else float(hip_amp)
    knee_amp = float(_gp.get("knee_amp", 1.0)) if knee_amp is None else float(knee_amp)
    # STIFFNESS is a tuned, cached gait param too (flywheel_breakthrough_plan): a body tuned to a stiffer leg
    # (kp/kd) deploys with it — the deploy verdict then matches the tune's credible op-point. Explicit kwarg wins.
    kp = float(_gp.get("kp", 32.0)) if kp is None else float(kp)
    kd = float(_gp.get("kd", 1.5)) if kd is None else float(kd)
    # `duty` IS NOT READ UNLESS `live_duty=True` (default OFF). It is deliberately absent from the five lines
    # above, and that is not an oversight in the cache — it is INERT IN THIS FUNCTION. The swing fraction actually
    # used is `lift_duty`, derived STRUCTURALLY below from the static-stability margin (`beta`: 0.75 for a quad ->
    # lift_duty 0.25, which is why the signature default LOOKS like the live value and is not). On the grounded
    # authored dog (MEASURED 2026-08-01):
    # duty = 0.12 / 0.25 / 0.42 all give forward = +0.345000 exactly, identical to six decimal places.
    #
    # This mattered beyond documentation, because `gait_search.PARAM_NAMES` used to SEARCH `duty` over
    # [0.12, 0.42] and `bank_gait` stored it: the CEM spent a sixth of its dimensionality on a knob with no
    # effect, and the resulting variance-collapse was then mined and shown to operators as the bank's
    # tightest-clustered parameter. `duty` has since been REMOVED from the search space, the fitted op-point and
    # the mined hints (task #265) — see the note at `gait_search.PARAM_NAMES`. It survives HERE, as this
    # function's parameter, only because `live_duty` (default OFF, wired below at the lift_duty derivation) can
    # make it real. Turning that on is a REAL CONTROLLER CHANGE — it moves the gait of every body including the
    # canonical template the whole op-point is co-tuned with — and measured, it is not free, so it stays off.
    # docs/breaking_the_cotuning_wall.md §3.1.2 describes this as "read from 5 of 6"; it was stronger than that.

    from virturoid.services.appendage_map import build_appendage_map
    from virturoid.services.gait_engine import select_duty
    from virturoid.services.morph_graph import encode_robot
    model = compiled_model(robot_mjcf(gene), solver_iterations=20)
    data = mujoco.MjData(model); _reset_to_rest(model, data); mujoco.mj_forward(model, data)
    graph = encode_robot(model)
    if graph.base_jid < 0 or graph.n_tokens == 0:
        return {"finite": True, "survived": True, "forward": 0.0, "height_ratio": 1.0, "alive": steps,
                "cadence": 0.0, "support_frac": 0.0, "upright_frac": 1.0, "n_feet": 0, "speed": 0.0}
    bq = graph.base_qadr; z0 = float(data.qpos[bq + 2]) or 1.0
    qadr = np.asarray(graph.qadr, int); vadr = np.asarray(graph.vadr, int)
    act_u = np.asarray(graph.act_u, int); clamps = np.asarray(graph.clamps, float)
    q_def = np.array([float(data.qpos[a]) for a in qadr])
    # GEN-2: STRUCTURAL leg discovery + wave-gait phases for ANY leg count (was a quad-only leg{n}_{l|r} regex +
    # hardcoded 4-leg creep order). phi_leg = (rear->front rank * (1-beta) + 0.5*is_right) mod 1; beta from the
    # static-stability margin (a quad keeps the proven 0.75 crawl; a hexapod gets 0.5 tripod). The foot-lift
    # window (swing fraction) = 1-beta, so a crawl lifts one foot at a time and a tripod lifts half at a time.
    amap = build_appendage_map(model)
    legs_list = amap.legs
    beta = 0.75 if amap.n_legs == 4 else select_duty(amap, model)
    lift_duty = max(0.15, min(0.5, 1.0 - beta))
    if live_duty:                                             # OPT-IN: `duty` finally reaches the controller.
        lift_duty = max(0.05, min(0.9, float(duty)))          # Widened past the structural [0.15, 0.5] window on
        #                                                       purpose — the whole point is that the CEM's own
        #                                                       [0.12, 0.42] range becomes reachable end to end.
    xs = sorted({round(lg.tip_xy[0], 2) for lg in legs_list})
    rank_of = {x: i for i, x in enumerate(xs)}
    hip_k: dict = {}; knee_k: dict = {}; seg_of: dict = {}; is_right: dict = {}; hip_sign: dict = {}
    lift_sign: dict = {}
    lift_choice: dict = {}
    max_seg = max((rank_of[round(lg.tip_xy[0], 2)] for lg in legs_list), default=0)
    for i, lg in enumerate(legs_list):
        stride = lg.stride_tokens
        if not stride:
            continue
        seg_of[i] = rank_of[round(lg.tip_xy[0], 2)]; is_right[i] = 1.0 if lg.side < 0 else 0.0
        hip_k[i] = stride[0]
        # LIFT joint: the joint that MEASURABLY raises this leg's foot, among the fore-aft joints below the hip
        # (see `lift_joint_for_leg`). Was `stride[-1]` -- the DEEPEST fore-aft joint -- which is the knee on a
        # two-link animal leg and the ANKLE PITCH on a three-joint humanoid leg, leaving the knee frozen.
        # Identical to the old pick whenever the leg offers only one candidate, which is every quadruped.
        knee_k[i], _disc = lift_joint_for_leg(model, data, qadr, act_u, lg, hip_k[i])
        lift_sign[i] = lift_sign_for_leg(model, data, qadr, lg, knee_k[i])
        if _disc is not None and _disc["changed"]:
            lift_choice[i] = _disc
        # PROPULSION SIGN (general, MEASURED): +stride swings the foot FORWARD (+x) on some bodies, BACK on
        # others (hexapod +0.035 vs dog -0.026). Perturb the hip, measure the foot's dx, set the sign so the
        # planted foot pushes BACKWARD during stance -> forward propulsion for every leg on any body.
        _tb = int(lg.tip_body) or int(model.jnt_bodyid[int(model.actuator_trnid[act_u[lg.tokens[-1]], 0])])
        _qa = int(qadr[stride[0]]); _x0 = float(data.xpos[_tb][0])
        data.qpos[_qa] += 0.3; mujoco.mj_forward(model, data)
        _dx = float(data.xpos[_tb][0]) - _x0
        data.qpos[_qa] -= 0.3; mujoco.mj_forward(model, data)
        hip_sign[i] = 1.0 if _dx > 0 else -1.0
    # two wave directions: the metachronal wave travels rear->front (ph_fwd) or front->rear (ph_rev). Reversing
    # the leg-phase ORDER reverses the direction of travel (a reliable KINEMATIC reversal, unlike time-reversal
    # which contact friction breaks). The probe picks whichever actually carries the body +x.
    ph_fwd = {i: (seg_of[i] * (1.0 - beta) + 0.5 * is_right[i]) % 1.0 for i in hip_k}
    ph_rev = {i: ((max_seg - seg_of[i]) * (1.0 - beta) + 0.5 * is_right[i]) % 1.0 for i in hip_k}
    # ... EXCEPT WHEN THE REVERSAL IS THE IDENTITY MAP, which it is on a body with one fore-aft leg station and
    # on any hexapod. See the `_dir_collapsed` test at the direction/frequency probe below, which is where the
    # duplicated budget was actually being spent.
    # MANY-LEG METACHRONAL CRAWL (>=10 legs, e.g. a centipede): the default phase formula CLUSTERS a long body's
    # legs into few distinct phases, so at beta=0.5 (lift_duty ~0.5) HALF the legs swing at once -> the body
    # loses support and collapses (measured: a 14-leg body stands statically but sinks in ~65 steps under the
    # clustered gait). Fix = a true metachronal wave: order the legs head->tail per side, spread their phases
    # EVENLY across the cycle, and lift only ~1.5 legs at a time (small lift_duty) so >=12 of 14 feet stay
    # planted -> stable + propulsive (measured +0.09 m upright). Quad/hexapod/octopod (<10) keep the wave gait.
    if len(hip_k) >= 10:
        _order = sorted(hip_k, key=lambda i: (seg_of[i], is_right[i]))
        _rank = {i: r for r, i in enumerate(_order)}
        _n = len(hip_k)
        ph_fwd = {i: _rank[i] / _n for i in hip_k}
        ph_rev = {i: (_n - 1 - _rank[i]) / _n for i in hip_k}
        lift_duty = min(lift_duty, 1.4 / _n)                  # only ~1.3 legs in swing at once
        hip_amp = min(hip_amp, 0.3)                           # a solid fore-aft STRIDE for propulsion — the stiff
        #                                                       settled stance below holds the body up even at 0.6
        #                                                       (0.3 is the stable-forward sweet spot; 0.4+ nets backward with the integrated cosine propulsion)
        knee_amp = min(knee_amp, 0.35)                        # low knee lift so few feet leave the ground
        kp = max(kp, 160.0); kd = max(kd, 7.0)                # STIFF stance legs hold the long body up (soft kp=32
        #                                                       let it sink; measured kp~160 keeps height_ratio >0.6)
    if phase_lags is not None:                                # opt-in leg timing (see the docstring): the same
        _lag_x, _lag_side = (float(v) for v in phase_lags)    # formula as the wave above with its lags replaced
        ph_fwd = {i: (seg_of[i] * _lag_x + _lag_side * is_right[i]) % 1.0 for i in hip_k}
        ph_rev = {i: ((max_seg - seg_of[i]) * _lag_x + _lag_side * is_right[i]) % 1.0 for i in hip_k}
    # PER-JOINT PD GAINS (opt-in; see the docstring). The DEFAULT branch builds a flat list of the SAME python
    # float the loop used to close over, so the arithmetic in `_run` is unchanged term for term and the shipped
    # gait is byte-identical. Built HERE, after the many-leg block, so the >=10-leg stiffness floor applies to
    # the vectors exactly as it applies to the scalars.
    _gain_mode = ("recipe" if per_joint_gains is True else
                  (str(per_joint_gains) if per_joint_gains else ""))
    kp_of = [float(kp)] * graph.n_tokens
    kd_of = [float(kd)] * graph.n_tokens
    if _gain_mode:
        if _gain_mode not in ("recipe", "scaled"):
            raise ValueError(f"per_joint_gains must be False, True/'recipe' or 'scaled' (got {per_joint_gains!r})")
        _kpv, _kdv, _ = recipe_gains(model, graph)
        if _gain_mode == "scaled":
            # Keep the body's OPERATING POINT (the scalar kp/kd, which on a shipped robot is the one
            # `fit_gait_for_body` fitted to THIS body) and only redistribute it across joints by the recipe's
            # shape. Normalising on the MEDIAN means the typical joint keeps the fitted stiffness exactly.
            _kpv = _kpv * (float(kp) / max(1e-9, float(np.median(_kpv))))
            _kdv = _kdv * (float(kd) / max(1e-9, float(np.median(_kdv))))
        if len(hip_k) >= 10:                                  # same floor the scalar path just applied
            _kpv = np.maximum(_kpv, 160.0); _kdv = np.maximum(_kdv, 7.0)
        kp_of = [float(v) for v in _kpv]; kd_of = [float(v) for v in _kdv]
    dt = float(model.opt.timestep)
    # THE JOINT RANGE THE CONTROL PLAN RECORDS, built once so the plan and the optional target clamp read the same
    # numbers: the model's range for a limited joint, +-pi otherwise.
    _jlim = []
    for u in act_u:
        _jid = int(model.actuator_trnid[int(u), 0])
        _jlim.append([float(model.jnt_range[_jid][0]), float(model.jnt_range[_jid][1])]
                     if bool(model.jnt_limited[_jid]) else [-3.14159265, 3.14159265])
    _jnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[int(u), 0]))
               or f"joint_{int(model.actuator_trnid[int(u), 0])}" for u in act_u]
    _Shipped = None
    _dec = 1                                                  # the default law recomputes every physics step
    if as_shipped:
        if steer_fn is not None or turn_bias:
            raise ValueError("as_shipped runs the exported crawl controller, which has no steering input")
        from virturoid.services.gene_build import (
            _CRAWL_CONTROLLER_SOURCE,
            _EXPORT_CONTROL_HZ,
        )
        _ns: dict = {}
        exec(compile(_CRAWL_CONTROLLER_SOURCE, "<exported software/gait_controller.py>", "exec"), _ns)  # noqa: S102
        _Shipped = _ns["GaitController"]
        _hz = float(_EXPORT_CONTROL_HZ if control_hz is None else control_hz)
        _dec = max(1, round(1.0 / (max(1e-6, _hz) * dt)))
    elif control_hz is not None:
        raise ValueError("control_hz applies only with as_shipped=True")

    def _plan_core(ph_of: dict, freq_: float) -> dict:
        # The parameters the exported GaitController is built from: the plan below and the as_shipped rollout
        # read this one dict, so the program that ships and the program that was measured cannot differ.
        return {"joint_names": list(_jnames), "default_pose": [float(v) for v in q_def],
                "position_limits": [list(lim) for lim in _jlim], "frequency_hz": float(freq_),
                "hip_amp": float(hip_amp), "knee_amp": float(knee_amp), "lift_duty": float(lift_duty),
                "legs": [{"hip_index": int(hip_k[key]), "knee_index": int(knee_k[key]),
                          "phase": float(ph_of[key]), "hip_sign": float(hip_sign[key]),
                          "lift_sign": float(lift_sign[key])} for key in sorted(hip_k)]}
    # FEET, AS FOOT CLEARANCE: one per leg, its lowest point, measured from where it stands (see _FootClearance).
    # Measurement only: nothing here reaches the controller, so every trajectory is byte-identical to before.
    feet = _FootClearance(model, data, legs_list, act_u)

    def _yaw_of(d):
        q = d.qpos[bq + 3:bq + 7]
        return float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))

    def _run(ph_of: dict, freq_: float, nsteps: int, record: bool, turn_bias_: float = 0.0, steer_fn_=None,
             rec_ctrl: bool = False):
        d = mujoco.MjData(model); _reset_to_rest(model, d); mujoco.mj_forward(model, d)
        ctrl_rows = [] if rec_ctrl else None                  # v7-F3: the applied ctrl bytes, for parity replay
        _qref, _z0 = q_def, z0
        # Never as shipped: the exported program starts from the rest pose with no settle, so neither may this.
        if len(hip_k) >= 10 and _Shipped is None:              # MANY-LEG: settle to the NATURAL stance pose and
            for _ in range(150):                              # hold/measure from THAT (the baked q_def let a long
                mujoco.mj_step(model, d)                       # 14-leg body sink to hr 0.49; settling holds hr >0.6)
            _qref = np.array([float(d.qpos[qadr[k]]) for k in range(graph.n_tokens)])
            _z0 = float(d.qpos[bq + 2]) or z0
        x0 = float(d.qpos[bq]); y0 = float(d.qpos[bq + 1]); yaw0 = _yaw_of(d); alive = nsteps; hr = 1.0
        # COURSE ACCUMULATORS (task D5). `forward` below is world-frame delta-x, which a CIRCULAR path can book as
        # travel — measured, a body that walked a 2.2 m loop back past its own start line reported forward 1.582 m
        # and printed CREDIBLE WALK. Answering "did it go anywhere or did it go round" needs the PATH, not the two
        # endpoints, so both are integrated here per PHYSICS STEP: exact, independent of `frame_every` (a verdict
        # must not move because someone changed the trace sampling), and available even when nothing is recorded.
        # Measurement only — no control state is touched, so the gait is byte-identical.
        _px, _py, _yprev, _ydev, _path = x0, y0, yaw0, 0.0, 0.0
        _devs: list[float] = []                                # |unwrapped heading deviation from yaw0|, per step
        frames = [] if record else None
        foot_h = np.empty((nsteps + 1, feet.n))                # row 0 = the state the first step starts from
        foot_h[0] = feet.heights(d)
        feet.begin_skid()                                      # one rollout's skid (probes share `feet`)
        up_steps = 0
        inv = _Inversion()                                     # did it go upside down (measurement only)
        ship = _Shipped(_plan_core(ph_of, freq_)) if _Shipped is not None else None
        for t in range(nsteps):
            if ship is not None:                               # AS SHIPPED: the exported controller, at its rate
                if t % _dec == 0:
                    _out = ship.infer(t * dt)
                    tgt = np.empty(graph.n_tokens)
                    for k, n in enumerate(_jnames):
                        tgt[k] = float(_out[n])
            else:
                ph = freq_ * t * dt; tgt = _qref.copy()
                # closed-loop steering: a follower's steer_fn reads the live pose and returns the turn_bias that
                # points the body at its next waypoint (heading control). None -> the static turn_bias.
                tb = (float(steer_fn_(float(d.qpos[bq]), float(d.qpos[bq + 1]), _yaw_of(d)))
                      if steer_fn_ is not None else turn_bias_)
                for key in hip_k:
                    u = (ph + ph_of[key]) % 1.0                   # phase in [0,1): swing then stance
                    # EXPLICIT swing/stance step (physically-correct propulsion, ANY body): SWING lifts the foot +
                    # swings the hip forward (smooth cosine, no jerk); STANCE plants it + pushes the hip back ->
                    # the body advances. hip_sign aligns "forward" per leg. If the body still nets BACKWARD (its
                    # contact dynamics differ), the probe runs the whole CYCLE backward (dir_sign=-1) -> the clean
                    # time-reversal that reverses travel; we then REPORT the honest signed displacement (no abs).
                    if u < lift_duty:
                        lift = 0.5 * (1 - np.cos(2 * np.pi * u / lift_duty)); s = -np.cos(np.pi * u / lift_duty)
                    else:
                        lift = 0.0; s = np.cos(np.pi * (u - lift_duty) / max(1e-3, 1.0 - lift_duty))
                    tgt[knee_k[key]] = _qref[knee_k[key]] + knee_amp * lift_sign[key] * lift
                    # DIFFERENTIAL-STRIDE STEERING (like a diff-drive rover, but with legs): amplify the LEFT legs'
                    # stride and shrink the RIGHT (or vice-versa) so one side pushes harder -> the body YAWS.
                    # turn_bias 0 = straight; the follower sets it from the heading error to steer along a path.
                    amp_key = hip_amp * (1.0 + tb * (1.0 - 2.0 * is_right[key]))
                    tgt[hip_k[key]] = _qref[hip_k[key]] + amp_key * hip_sign[key] * s
            for k in range(graph.n_tokens):
                qv = float(d.qvel[vadr[k]])
                tau = kp_of[k] * (tgt[k] - float(d.qpos[qadr[k]])) - kd_of[k] * qv
                d.ctrl[act_u[k]] = float(np.clip(tau, -clamps[k], clamps[k]))
            if rec_ctrl:                                      # the exact torques that drive THIS step (parity leg:
                ctrl_rows.append(np.array(d.ctrl, dtype=float))  # replay these bytes into both engines, v7-F3)
            mujoco.mj_step(model, d)
            if not np.all(np.isfinite(d.qpos)):
                alive = t; break
            feet.note_skid(d, dt, d.qpos[bq], d.qpos[bq + 1], d.qpos[bq + 2])  # skid + timing (measurement)
            if record and t % frame_every == 0:
                frames.append(d.qpos.copy())
            _x = float(d.qpos[bq]); _y = float(d.qpos[bq + 1])
            _path += ((_x - _px) ** 2 + (_y - _py) ** 2) ** 0.5
            _px, _py = _x, _y
            _yn = _yaw_of(d)
            _ydev += _math.atan2(_math.sin(_yn - _yprev), _math.cos(_yn - _yprev))   # wrap the STEP, integrate the
            _yprev = _yn                                                            # total -> a full turn reads 360
            _devs.append(abs(_ydev))
            z = float(d.qpos[bq + 2]); hr = min(1.0, max(0.0, z / _z0))
            q = d.qpos[bq + 3:bq + 7]; upr = 1.0 - 2.0 * (float(q[1]) ** 2 + float(q[2]) ** 2)
            if upr < 0.0:                                     # past 90 deg of tilt: UPSIDE DOWN (see _Inversion)
                inv.note(t, q, upr)
            if z < 0.5 * _z0:
                alive = t; break
            if z > 0.7 * _z0 and upr > 0.6:
                up_steps += 1
            foot_h[t + 1] = feet.heights(d)
        # Lifts and support are read once the rollout is over, because "where a foot stands" is a property of the
        # whole rollout (see _FootClearance.count). Rows 0..alive are exactly the states the old per-step count saw.
        lifts, support_steps = feet.count(foot_h[:alive + 1])
        forward = float(d.qpos[bq] - x0)                      # + = the walk direction the dir_sign probe selected
        # UNWRAPPED. This used to be `atan2(sin(yaw-yaw0), cos(yaw-yaw0))`, which is the yaw MODULO a full turn:
        # a body that turned 190 deg reported -170 (the wrong WAY round), and one that turned a full 360 reported
        # 0 — the two headings a locomotion verdict most needs to tell apart from "went straight". The integrated
        # value is the honest one and is what `gait_quality.course_summary` gates on. Small turns (every existing
        # caller: tests/test_legged_steering asserts opposite-sign yaw at +-0.5 bias over 1200 steps, ~22 deg) are
        # numerically unchanged, because below 180 deg the two definitions agree exactly.
        yaw_change = float(_ydev)
        _net = float(((float(d.qpos[bq]) - x0) ** 2 + (float(d.qpos[bq + 1]) - y0) ** 2) ** 0.5)
        _T = max(1, alive) * dt
        _by_height = bool(alive >= nsteps and hr > 0.6)       # the height test, all `survived` used to be
        res = {"finite": True, "forward": round(forward, 3), "height_ratio": round(hr, 3), "alive": alive,
               # a body that went UPSIDE DOWN did not survive, however high its trunk ended (see _Inversion)
               "survived": _by_height and inv.at is None,
               "speed": round(forward / max(1, alive) / dt, 3),
               "cadence": round(lifts / _T, 2), "upright_frac": round(up_steps / max(1, alive), 3),
               "support_frac": round(support_steps / max(1, alive), 3), "n_feet": int(feet.n),
               "yaw_change": round(yaw_change, 3), "lateral": round(float(d.qpos[bq + 1] - y0), 3),
               # THE COURSE IT ACTUALLY HELD, so a LOOP cannot present as a straight line. `forward` alone is two
               # endpoints; these are the path between them. `gait_quality.course_summary` gates on them and
               # `classify` puts them in the verdict string. p95 (not max) for the reason `orientation_summary`
               # gives: heading oscillates within every stride, so a max would read stride wobble as a turn.
               "path_m": round(_path, 3), "net_m": round(_net, 3),
               "straightness": round(_net / _path, 3) if _path > 1e-6 else 0.0,
               "heading_dev_p95_deg": round(float(np.degrees(np.percentile(_devs, 95))) if _devs else 0.0, 1),
               "heading_dev_max_deg": round(float(np.degrees(max(_devs))) if _devs else 0.0, 1),
               "gait": "crawl", "n_tokens": graph.n_tokens,
               # THE HORIZON THIS RESULT WAS MEASURED AT, and the trace's sampling stride. Without these two a
               # metrics dict cannot say how long anyone looked, so `gait_quality.settling` cannot tell a walk
               # from a drift-before-falling and every verdict is implicitly a claim about a horizon nobody
               # recorded (task #267). `alive` is NOT a substitute: it equals `steps` for every survivor.
               "steps": int(nsteps), "frame_every": int(frame_every) if record else 0}
        res.update(inv.disclose(alive, _by_height))           # {} unless it went upside down: then when / how long
        res.update(feet.skid_disclosure())                    # {} unless it travelled
        res.update(feet.timing_disclosure())                  # duty, flights: walk or run
        if _gain_mode:                                        # disclosure, only when the opt-in flag is on, so
            res["gain_mode"] = _gain_mode                     # the default result dict is unchanged key for key
            res["kp_span"] = [round(min(kp_of), 3), round(max(kp_of), 3)]
        if live_duty:
            res["lift_duty"] = round(float(lift_duty), 4)
        if record:
            res["qpos_frames"] = frames or []
        if rec_ctrl:
            res["ctrl_trace"] = np.asarray(ctrl_rows) if ctrl_rows else np.zeros((0, int(model.nu)))
        return res

    # AUTO-TUNE (general, MEASURED — no per-body hardcoded params): the gait's net travel is body-sensitive in
    # BOTH wave direction and step frequency (a hexapod nets +0.47 at freq 2.5 but -0.15 at 1.5). Probe both
    # wave directions x two frequencies on a short run, then walk with whichever carries the body furthest +x.
    # The reported forward is the HONEST signed displacement of the chosen run (a body that can't walk stays
    # near 0, never masked). This is the scripted PRIOR; the learned residual (GEN-8) refines it further.
    if not hip_k:
        return _run(ph_fwd, freq, steps, record_qpos, turn_bias, steer_fn, rec_ctrl=record_ctrl)
    # THE DIRECTION ARM CAN BE DEGENERATE, and when it is, half this budget used to buy nothing. Reversing the
    # metachronal wave shifts leg `i` by `(max_seg - 2*seg_i) * (1 - beta)` cycles -- which is a WHOLE number of
    # cycles, i.e. nothing at all, on two shapes of body that we ship:
    #   * ONE fore-aft station (any biped, and any four-legged body whose legs sit at one x): `seg` and
    #     `max_seg` are both 0, so `ph_rev` IS `ph_fwd` term for term. VERIFIED: a composed biped and a real
    #     Menagerie G1 both give {0: 0.0, 1: 0.5} in "both" directions.
    #   * an ODD number of stations at the tripod duty beta = 0.5 -- which is EVERY HEXAPOD. Three stations
    #     means `max_seg` = 2 and `(1 - beta)` = 0.5, so the reversal shifts every leg by exactly 1.0 cycle.
    #     This one was found by MEASURING the fix, not by reading the code: a hexapod looks like it has a wave.
    # So two of every four probe rollouts were byte-identical re-runs, on every evaluation of such a body, and
    # silently. Detected structurally rather than by leg count, because neither shape above IS a leg count.
    #
    # The freed half is spent, not saved: the frequency ladder extends from two points to four, one step of the
    # same 1.7x ratio in each direction, so the search is a STRICT SUPERSET of the shipped one at an unchanged
    # four rollouts. Frequency is the axis worth spending it on -- it is the one probe coordinate this gait is
    # measurably sensitive to (a hexapod nets +0.47 m at 2.5 Hz and -0.15 m at 1.5 Hz on the same body).
    #
    # MEASURED BLAST RADIUS of spending it (48 body x operating-point cells, full result dicts compared):
    # 45 byte-identical; the 3 that move are all the authored hexapod at operating points AWAY from its own
    # fitted one, and all 3 move FORWARD (-0.098 -> +0.191 m, -0.105 -> +0.057 m, +0.015 -> +0.046 m; two are
    # sign flips from backward to forward). At its FITTED point the hexapod is byte-identical. The cost is
    # support: it wins those metres at a higher stride frequency, so `support_frac` falls (0.907 -> 0.577 at
    # the shipped default) -- fewer feet planted at once. Better travel, thinner static margin, stated here so
    # nobody has to rediscover it.
    _dir_collapsed = all(abs(ph_fwd[i] - ph_rev[i]) < 1e-9 for i in hip_k)
    _dirs = (ph_fwd,) if _dir_collapsed else (ph_fwd, ph_rev)
    _fqs = ((freq / 1.7, freq, freq * 1.7, freq * 1.7 * 1.7) if _dir_collapsed else (freq, freq * 1.7))
    best_phd, best_fq, best_fwd = ph_fwd, freq, -1e9
    for phd in _dirs:
        for fq in _fqs:
            f = _run(phd, fq, min(350, steps), False)["forward"]   # direction/freq probe is straight (turn_bias 0)
            if f > best_fwd:
                best_fwd, best_phd, best_fq = f, phd, fq
    out = _run(best_phd, best_fq, steps, record_qpos, turn_bias, steer_fn, rec_ctrl=record_ctrl)
    if _dir_collapsed:
        # SAY SO. A result that silently ran half the search it claims to have run is the defect; a result that
        # names the arm it dropped and why is the fix. Present only on bodies where the collapse is real, so
        # every existing consumer of a quadruped/hexapod result sees the dict it always saw, key for key.
        out["direction_probe"] = {
            "arms": 1,
            "reason": (f"reversing the metachronal wave shifts every leg by a whole number of cycles on this "
                       f"body ({len(xs)} fore-aft leg station(s) at duty beta={beta:.2f}), so the reversed "
                       f"wave is phase-identical to the forward one -- there is no wave to reverse"),
            "stations": int(len(xs)),
            "beta": round(float(beta), 4),
            "budget_spent_on": "frequency",
            "frequencies_hz": [round(float(v), 4) for v in _fqs],
        }
    if lift_choice:
        # SAY SO, likewise, when the lift joint is not the one a reader of the old code would expect.
        out["lift_joints"] = {int(i): {"picked": int(d["picked"]),
                                       "deepest_fore_aft": int(d["depth_rule_picked"])}
                              for i, d in sorted(lift_choice.items())}
    if return_control_plan:
        # Freeze the measured direction/frequency probe and the structural leg
        # map.  Deployment must never repeat a physics probe: this plan is the
        # exact open-loop target law the rollout just evaluated.
        core = _plan_core(best_phd, best_fq)
        # The many-leg gait derives its reference pose after a dynamic settle;
        # that cannot truthfully be reproduced by a stateless target program.
        # Do not export it as though it could.  The caller can fall back to the
        # explicitly-labelled trot starter rather than shipping a mismatched
        # controller.
        # Per-joint gains are NOT representable in this scalar-kp target program, so a plan produced under them
        # would describe a controller that is not the one just measured. Refuse to call it exportable and carry
        # the vectors alongside for an exporter that can consume them.
        exportable = len(hip_k) > 0 and len(hip_k) < 10 and not _gain_mode
        out["control_plan"] = {
            "exportable": exportable,
            "reason": (None if exportable else
                       ("per-joint PD gains are not representable in a scalar-kp target program" if _gain_mode
                        else "crawl requires a dynamic settled reference pose or has no leg map")),
            "policy_type": "crawl_wave_gait",
            "joint_names": core["joint_names"],
            "default_pose": core["default_pose"],
            "position_limits": core["position_limits"],
            "frequency_hz": core["frequency_hz"],
            "hip_amp": core["hip_amp"],
            "knee_amp": core["knee_amp"],
            "lift_duty": core["lift_duty"],
            "kp": float(kp),
            "kd": float(kd),
            "legs": core["legs"],
        }
        if _gain_mode:
            out["control_plan"].update({"gain_mode": _gain_mode,
                                        "kp_per_joint": [round(v, 4) for v in kp_of],
                                        "kd_per_joint": [round(v, 4) for v in kd_of]})
    if as_shipped:
        # SAY WHICH LAW RAN, only when it is not the default, so the default dict is unchanged key for key.
        law = {"as_shipped": True, "control_hz": round(1.0 / (_dec * dt), 6), "hold_steps": int(_dec)}
        out["target_law"] = law
        if "control_plan" in out:
            out["control_plan"]["tuned_law"] = dict(law)
    return out


def extract_crawl_gait_params(gene, *, tune_steps: int = 500, verify_steps: int | None = None) -> dict | None:
    """Freeze a credible crawl gait into standalone target-controller data.

    The export counterpart to :func:`crawl_gait_rollout`: select once in MuJoCo, keep the selected wave direction
    and structural token map, and return the plan only when THE CONTROLLER THAT SHIPS clears the shared
    credibility gate. A non-credible crawl is intentionally not exported.

    WHAT IS TUNED AND VERIFIED IS THE SHIPPED CONTROLLER. Every rollout here runs ``as_shipped`` (the exported
    ``GaitController`` source, clamped to the joint range, sampled at the export rate), and the verdict quoted is
    ``gene_build._run_exported_controller`` on the plan itself, with its qpos trace. It used to be the default
    crawl law, run without a trace. MEASURED 2026-12-08 on 25 composed bodies at their own operating points: that
    law called 22 of them a CREDIBLE WALK and the program that shipped walked 8, because the default law lets
    targets run up to 1 rad past a joint's range (about 5% of them) and recomputes them every physics step,
    while the shipped controller clamps and samples at 50 Hz. And without the trace the level gate never ran: 3
    of the 25 plans were LURCHES, with pitch or roll above 20 degrees sustained, labelled ``verified_walk``.

    The export-time tune does not overwrite ``metadata['gait_params']``: the body's own operating point is
    what the rest of the product measures it at, and an export should not move it. The program records the point
    it was frozen from in ``operating_point``.

    ``verify_steps`` defaults to the horizon a walk is judged at (``gait_flywheel._SETTLE_STEPS``), not the
    2.4 s this used to verify at. MEASURED 2026-12-08 on the 32 corpus bodies: 3 of the 10 crawl plans that
    verified at 1200 steps reared over backwards between 3.2 and 5.4 s. The plan itself comes from the crawl's
    direction/frequency probe, whose 350-step arms do not depend on how long the rollout that carries them runs,
    so that rollout stays short.
    """
    import math

    from virturoid.services import gene_build as GB

    if verify_steps is None:
        from virturoid.services.gait_flywheel import _SETTLE_STEPS
        verify_steps = _SETTLE_STEPS

    # THE BODY'S OWN OPERATING POINT FIRST. This used to run its own ``tune_crawl_gait`` grid at export time and
    # ignore the operating point the body carries, so a body fitted by create_robot or trained by a training door
    # shipped a controller nobody had verified: the grid's freq/amplitudes, with ``crawl_gait_rollout`` reading
    # kp/kd off ``metadata['gait_params']``. ``verdict_certificate`` has measured and disclosed the mismatch since
    # (freq 2.056 / hip 0.746 / knee 0.770 deployed, 2.55 / 0.9 / 1.0 shipped). MEASURED 2026-10-11 through the
    # MCP server on a composed quadruped that train_held had fitted to a 10.5 m CREDIBLE WALK: the export grid
    # found no credible crawl, so the package fell back to the trot starter, which crouched backwards (-0.254 m).
    # So the body's own point is frozen and checked here, and the grid runs only for a body that has none, or
    # whose own point does not walk as shipped, where it remains an honest starting point.
    own = {k: float(v) for k, v in (((getattr(gene, "metadata", None) or {}).get("gait_params")) or {}).items()
           if k in ("freq", "hip_amp", "knee_amp", "kp", "kd") and isinstance(v, (int, float))
           and not isinstance(v, bool) and math.isfinite(float(v))}
    attempts = ([("held", own)] if own else []) + [("export_tune", None)]
    for source, params in attempts:
        if params is None:
            tuned = tune_crawl_gait(gene, steps=tune_steps, cache=False, as_shipped=True)
            params = {k: float(tuned[k]) for k in ("freq", "hip_amp", "knee_amp", "kp", "kd")}
        result = crawl_gait_rollout(gene, steps=1200, return_control_plan=True, as_shipped=True, **params)
        plan = result.get("control_plan") or {}
        if not plan.get("exportable"):
            continue
        # VERIFIED BY THE CODE THAT VERIFIES THE PACKAGE, on the plan as it will be written.
        measured = GB._run_exported_controller(gene, {"control_frequency_hz": float(GB._EXPORT_CONTROL_HZ), **plan},
                                               GB._CRAWL_CONTROLLER_SOURCE, steps=verify_steps)
        verdict = str(measured["verdict"])
        if verdict.startswith("CREDIBLE"):
            return {
                **plan,
                "verified_walk": True,
                "operating_point_source": source,
                # THE POINT THE PROGRAM WAS FROZEN FROM, which ``frequency_hz`` above is not: the crawl probes a
                # frequency ladder (freq / 1.7, freq, freq x 1.7, ...) and freezes the one that travels furthest, so
                # a 2.49 Hz operating point ships a 4.23 Hz wave. The certificate compares THIS with the point the
                # verdict ran, and could only answer "cannot tell" while the program recorded the derived number.
                "operating_point": {"freq": float(params["freq"]), "hip_amp": float(params["hip_amp"]),
                                    "knee_amp": float(params["knee_amp"]), "kp": float(plan["kp"]),
                                    "kd": float(plan["kd"])},
                "sim_forward_m": round(float(measured.get("forward", 0.0)), 3),
                "sim_verdict": verdict,
                "sim_cadence_hz": round(float(measured.get("cadence", 0.0)), 3),
                "sim_upright_frac": round(float(measured.get("upright_frac", 0.0)), 3),
            }
    return None


def legged_steer_to_goal(gene, goal_xy, *, steps: int = 4000, gain: float = 1.6, cap: float = 0.75,
                         reach_radius: float = 0.6) -> dict:
    """Closed-loop heading control for a legged body: run the crawl gait with a pure-pursuit ``steer_fn`` that
    differentially strides the legs (see ``crawl_gait_rollout``'s ``turn_bias``) to point the body at ``goal_xy``.
    MEASURED (walkable quad): reaches forward-cone goals precisely — (2.2, +-0.6) and (1.8, 1.0) all within ~0.1 m.
    HONEST LIMIT: scripted differential steering handles course-correction, NOT sharp (>~60 deg) turns or tight
    mazes — a goal behind the body, or dense corridors, need the LEARNED steering policy (``nav_learned``, GPU).
    So this is legged navigation to a goal roughly ahead, not omnidirectional. Returns reached/dist + the metrics."""
    import math

    import numpy as np
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    # THE CLOSEST APPROACH, not only where the run ended. "Reached" read the final position alone, so a body
    # that walked THROUGH the goal and kept going failed: measured 2026-10-11, once the crawl's swing lifted
    # the feet the template passed (2.2, 0) and stopped 0.61 m beyond it. The run does not stop at the goal.
    seen = {"origin": None, "closest": float("inf")}

    def _steer(x, y, yaw):
        if seen["origin"] is None:
            seen["origin"] = (x, y)
        ox, oy = seen["origin"]
        seen["closest"] = min(seen["closest"], math.hypot((x - ox) - gx, (y - oy) - gy))
        err = math.atan2(math.sin(math.atan2(gy - y, gx - x) - yaw), math.cos(math.atan2(gy - y, gx - x) - yaw))
        return float(np.clip(-gain * err, -cap, cap))          # -err: negative turn_bias -> +yaw (turn left)

    r = crawl_gait_rollout(gene, steps=steps, steer_fn=_steer)
    fx, fy = float(r.get("forward", 0.0)), float(r.get("lateral", 0.0))   # net world displacement from the origin
    dist = float(math.hypot(fx - gx, fy - gy))
    closest = min(dist, seen["closest"])
    r.update({"goal_xy": [gx, gy], "final_xy": [round(fx, 3), round(fy, 3)], "goal_dist": round(dist, 3),
              "closest_m": round(closest, 3), "reached_goal": bool(closest < reach_radius)})
    return r


def serpentine_rollout(gene, *, steps: int = 2500, amp: float = 0.6, wavenum: float = 0.9, freq: float = 1.4,
                       kp: float = 20.0, kd: float = 0.6, record_qpos: bool = False, frame_every: int = 5) -> dict:
    """LAND SERPENTINE locomotion for a LIMBLESS serial spine (a snake): a lateral travelling wave down the
    spine's revolute joints undulates the body forward against ground friction (the land analogue of the aquatic
    undulator). A snake has NO legs, so the leg-based crawl gait can't drive it — it just falls; this drives the
    spine directly. MEASURED (composed snake): ~0.44 m net travel on a normal floor. Probes BOTH wave directions
    and keeps whichever carries the body further (the honest net planar displacement, never masked)."""
    import mujoco
    import numpy as np

    from virturoid.services.morph_graph import encode_robot
    model = compiled_model(robot_mjcf(gene), solver_iterations=20)
    graph = encode_robot(model)
    if graph.base_jid < 0 or graph.n_tokens == 0 or model.nu == 0:
        return {"finite": True, "survived": True, "forward": 0.0, "planar_m": 0.0,
                "n_actuators": int(model.nu), "gait": "serpentine", "n_tokens": int(getattr(graph, "n_tokens", 0))}
    bq = graph.base_qadr
    qadr = np.asarray(graph.qadr, int); vadr = np.asarray(graph.vadr, int); act_u = np.asarray(graph.act_u, int)
    clamps = np.asarray(graph.clamps, float)
    dt = float(model.opt.timestep)

    def _run(direction: float, record: bool):
        d = mujoco.MjData(model); _reset_to_rest(model, d); mujoco.mj_forward(model, d)
        p0 = np.array(d.qpos[bq:bq + 2]).copy(); alive = steps
        frames = [] if record else None
        for t in range(steps):
            ph = 2 * np.pi * t * dt * freq
            for k in range(graph.n_tokens):
                tgt = amp * np.sin(ph - direction * k * wavenum)     # travelling wave head->tail (or reversed)
                tau = kp * (tgt - float(d.qpos[qadr[k]])) - kd * float(d.qvel[vadr[k]])
                d.ctrl[act_u[k]] = float(np.clip(tau, -clamps[k], clamps[k]))
            mujoco.mj_step(model, d)
            if not np.all(np.isfinite(d.qpos)):
                alive = t; break
            if record and t % frame_every == 0:
                frames.append(d.qpos.copy())
        disp = np.array(d.qpos[bq:bq + 2]) - p0
        return float(np.hypot(*disp)), alive, frames, bool(np.all(np.isfinite(d.qpos)))

    fwd_a = _run(1.0, False)[0]
    fwd_b = _run(-1.0, False)[0]
    planar, alive, frames, finite = _run(1.0 if fwd_a >= fwd_b else -1.0, record_qpos)
    res = {"finite": finite, "survived": bool(alive >= steps and finite), "forward": round(planar, 3),
           "planar_m": round(planar, 3), "alive": alive, "n_actuators": int(model.nu),
           "n_tokens": int(graph.n_tokens), "gait": "serpentine"}
    if record_qpos:
        res["qpos_frames"] = frames or []
    return res


def recipe_robustness(gene, policy: MorphPolicy | None = None, *, n: int = 8, gain: float = 0.15,
                      mass: float = 0.1, damping: float = 0.2, friction: float = 0.3, seed: int = 0,
                      steps: int = 900, **kw) -> dict:
    """SIM2REAL robustness eval: run ``n`` rollouts under RANDOMIZED dynamics — per-trial actuator-gain, link
    mass+inertia, joint damping, and ground/foot friction perturbations applied to the compiled model — and
    report how often the policy still WALKS (survives + steps + moves forward). A policy that overfits one set
    of dynamics degrades here; a domain-randomized / robust one holds up. Uses recipe_rollout_morph's
    model_perturb hook, so the rollout itself is unchanged (this is the CPU mirror of the GPU --dr eval)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(n):
        g = float(1.0 + gain * (2 * rng.random() - 1))
        m = float(1.0 + mass * (2 * rng.random() - 1))
        d = float(1.0 + damping * rng.random())             # damping only ADDS (friction rarely negative)
        f = float(1.0 + friction * (2 * rng.random() - 1))

        def _pert(model, _g=g, _m=m, _d=d, _f=f):
            model.actuator_gainprm[:, 0] *= _g              # motor gain (actuator strength)
            model.body_mass[1:] *= _m; model.body_inertia[1:] *= _m   # link mass + inertia (skip world body 0)
            model.dof_damping[:] *= _d                      # joint damping / friction
            model.geom_friction[:, 0] *= _f                 # tangential ground/foot friction
        res.append(recipe_rollout_morph(gene, policy, steps=steps, model_perturb=_pert, **kw))
    walked = [r for r in res if r.get("survived") and r.get("cadence", 0.0) >= 1.0 and r.get("forward", 0.0) > 0.15]
    fwd = [float(r.get("forward", 0.0)) for r in res]
    return {"n": n, "survival_rate": round(len(walked) / max(1, n), 3),
            "mean_forward": round(float(np.mean(fwd)), 3), "min_forward": round(float(min(fwd)), 3),
            "mean_cadence": round(float(np.mean([float(r.get("cadence", 0.0)) for r in res])), 2)}
