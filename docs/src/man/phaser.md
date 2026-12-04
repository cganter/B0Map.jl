```@meta
CurrentModule = B0Map
```

# PHASER

Subspace-based **PHASE** **R**egularization allows stabilizing local fitting by
1. searching for a smooth B0 map to describe available data.
2. (optionally) using this smooth map as a starting value for local fitting.

See [link to follow] for details on how PHASER works.

## Implementation

PHASER is invoked by calling the method
```@docs
B0map!
```

## Auxiliary routine

```@docs
phaser!
```