# Documentation

This docs contains detailed documentation for the CausalRL project.

## Available Documents

### [TOYFACTORY_COMPARISON.md](TOYFACTORY_COMPARISON.md)
Comprehensive visual comparison between standard and delayed ToyFactory environments. Includes:
- Timeline visualizations
- Learning algorithm comparisons (TD(0) vs TD(λ))
- Option structure diagrams
- GVF prediction examples
- STOMP progression overview
- **Links to interactive HTML visualizations** with episode-level GVF evolution charts

## Interactive Visualizations

### [Standard ToyFactory Visualization](toyfactory_standard_visualization.html)
Interactive HTML report for the standard (immediate feedback) ToyFactory environment:
- Training metrics and learning curves
- GVF confidence evolution
- Interactive episode selector with parallel GVF evolution charts
- Shows 3 GVFs: predict_bell, predict_whistle, predict_none
- Demonstrates Ladder 1 (Association) learning with confounding

### [Delayed ToyFactory Visualization](toyfactory_delayed_visualization.html)
Interactive HTML report for the delayed (multi-step) ToyFactory environment:
- Training metrics with option tracking
- Eligibility trace explanation
- Interactive episode selector with parallel GVF evolution charts
- Shows 4 GVFs: predict_bell, predict_whistle, predict_any_sound, predict_time_to_sound
- Demonstrates Options framework and temporal abstraction
- Option termination markers on timeline

## Quick Links

### Environments
- **Standard ToyFactory**: [src/causalrl/envs/toy_factory.py](../src/causalrl/envs/toy_factory.py)
  - Ladder 1 (Association) demonstration
  - Immediate stimulus-response feedback

- **Delayed ToyFactory**: [src/causalrl/envs/toy_factory_delayed.py](../src/causalrl/envs/toy_factory_delayed.py)
  - Options demonstration (temporally extended actions)
  - Delayed stimulus-response (2-5 steps)
  - Multi-step predictions with GVFs

### Demos
- **Standard Demo**: `python scripts/train.py --config configs/toy_factory_ladder1.yaml`
- **Delayed Demo**: `python scripts/demo_delayed_factory.py`
- **Comparison**: `python scripts/compare_factory_variants.py`

### Results
- **Standard Results**: [results/toy_factory_ladder1/](../results/toy_factory_ladder1/)
- **Delayed Results**: [results/toy_factory_delayed/](../results/toy_factory_delayed/)

## Key Concepts

### Pearl's Ladder of Causality

1. **Ladder 1 (Association)**: Learn P(Y | X) from observation
   - Example: "Red objects usually make bell sounds"
   - Limitation: Cannot distinguish causation from correlation
   - Implemented in: Both ToyFactory variants

2. **Ladder 2 (Intervention)**: Learn P(Y | do(X)) from manipulation
   - Example: "When I force red (breaking confound), bell appears"
   - Reveals: Color causes sound, not shape
   - Status: Planned future extension

3. **Ladder 3 (Counterfactual)**: Reason about "what if?"
   - Example: "If I had chosen blue instead, whistle would have appeared"
   - Requires: Causal model from Ladder 2
   - Implemented in: CounterfactualRL agent (other environments)

### Options Framework (Sutton et al. 1999)

An **Option** is a temporally extended action consisting of:
- **Initiation set I**: States where option can start
- **Policy π**: How to behave during execution
- **Termination β**: When the option ends

Example in ToyFactoryDelayed:
```python
observe_until_sound = Option(
    initiation=lambda s: s.has_pending_stimulus,
    policy=lambda s: "observe",
    termination=lambda s: s.sound_appeared
)
```

### STOMP Progression (Sutton et al. 2024)

**S**ub**T**ask → **O**ption → **M**odel → **P**lanning

1. **SubTask**: Define what to learn via GVFs (General Value Functions)
2. **Option**: Learn policies that solve subtasks
3. **Model**: Learn transition dynamics of options
4. **Planning**: Use option models for abstract reasoning

Current implementation status:
- ✅ Steps 1-2: SubTask + Option (implicit in ToyFactoryDelayed)
- 🔜 Steps 3-4: Model + Planning (future work)

### Eligibility Traces (TD(λ))

Multi-step credit assignment via decaying traces:

```
e₀ = 1.0         (current state)
e₁ = γλe₀ = 0.7  (1 step ago)
e₂ = γλe₁ = 0.49 (2 steps ago)
e₃ = γλe₂ = 0.34 (3 steps ago)
```

When reward/outcome appears, credit propagates backward:
```
V(sₜ₋₃) ← V(sₜ₋₃) + α·δₜ·e₃
V(sₜ₋₂) ← V(sₜ₋₂) + α·δₜ·e₂
V(sₜ₋₁) ← V(sₜ₋₁) + α·δₜ·e₁
V(sₜ)   ← V(sₜ)   + α·δₜ·e₀
```

Essential for delayed feedback environments!

## Architecture Overview

```
CausalRL
├── Environments (what to learn in)
│   ├── ToyFactory (Ladder 1, immediate)
│   ├── ToyFactoryDelayed (Ladder 1 + Options)
│   └── [Future: ToyFactoryInterventions (Ladder 2)]
│
├── Agents (how to learn)
│   ├── GVFLearner (association learning, STOMP Step 1)
│   ├── CounterfactualRL (Ladder 3 reasoning)
│   └── [Future: OptionLearner (STOMP Steps 2-3)]
│
└── Core Components
    ├── GVF (general value functions)
    ├── Option (temporal abstraction)
    ├── WorldModel (transition dynamics)
    └── OFC (adaptive counterfactual weighting)
```

## Research Context

This implementation bridges four research areas:

1. **Counterfactual RL** (Zhang et al. 2015)
   - Learn from both chosen and unchosen actions
   - Composite prediction errors: δ = δ_actual + α·δ_cf

2. **Neuroscience** (Kishida et al. 2016)
   - Dopaminergic signals encode composite errors
   - OFC modulates counterfactual weighting

3. **Causal Inference** (Pearl 2018)
   - Ladder of causality applied to RL
   - Interventions reveal causal structure

4. **Temporal Abstraction** (Sutton et al. 1999, 2024)
   - Options for hierarchical reasoning
   - STOMP progression for model-based RL

## Getting Started

### Installation
```bash
pip install -e ".[dev]"
```

### Run Tests
```bash
pytest tests/ -v
```

### Try the Demos
```bash
# Interactive delayed environment demo
python scripts/demo_delayed_factory.py

# Side-by-side comparison
python scripts/compare_factory_variants.py

# Train GVFs on delayed environment
python scripts/train.py --config configs/toy_factory_delayed.yaml
```

## References

1. Sutton, R. S., Precup, D., & Singh, S. (1999). Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning. *Artificial Intelligence*, 112(1-2), 181-211.

2. Sutton, R. S., Machado, M. C., Holland, G. Z., et al. (2024). Reward-Respecting Subtasks for Model-Based Reinforcement Learning. *arXiv preprint*.

3. Pearl, J. (2018). *The Book of Why: The New Science of Cause and Effect*. Basic Books.

4. Zhang, S., Sutton, R. S., Mahmood, A. R., & White, M. (2015). Average reward model-free reinforcement learning: a parameter study. *arXiv preprint arXiv:1506.02580*.

5. Kishida, K. T., et al. (2016). Sub-second dopamine detection in human striatum. *PLOS ONE*, 11(8), e0158124.

## Contributing

When adding new features:
1. Follow existing code structure and naming conventions
2. Add comprehensive tests (aim for >90% coverage)
3. Update relevant documentation
4. Add config files for new experiments
5. Include visualization/demo scripts when appropriate

## License

[License information here]

---

**Last Updated**: 2026-03-03
**Version**: 1.0 (ToyFactoryDelayed implementation)
