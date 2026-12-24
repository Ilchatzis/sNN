# Temporal-Coded Spiking Neural Network Framework

An ongoing project to develop a flexible Spiking Neural Network (SNN) framework from scratch in Python, with an emphasis on temporal neural dynamics, biologically inspired learning mechanisms, and adaptive network connectivity.

The goal is to explore how biologically inspired principles can give rise to adaptive neural networks, and to provide a foundation for experimenting with different network architectures and learning mechanisms.

## Current Implementation

The framework currently includes:

- **Neuronal dynamics:** Implementation of the temporal dynamics governing neuronal behavior.
- **Synaptic connections:** Synapse objects connecting neurons, with configurable parameters.
- **Network architecture:** A Network object responsible for managing the simulation and updating the network at each timestep.
- **Time management:** A global simulation clock with a configurable timestep (currently set to 1 ms).
- **Network connectivity:** Support for constructing different network structures, including one-to-one, many-to-one, and recurrent connections.

The core components are designed to be configurable and modular, allowing different network structures and parameterizations to be explored.

## In Development

The current focus is on introducing biologically inspired learning and adaptation mechanisms.

Areas of investigation include:

- **Synaptic plasticity:** Exploring spike-timing-dependent plasticity (STDP) and reward-modulated STDP (R-STDP).
- **Structural plasticity:** Investigating mechanisms through which network connectivity can adapt, allowing the architecture itself to evolve in response to activity and task requirements.

The intention is to explore mechanisms beyond fixed network architectures, with an emphasis on biologically plausible principles of adaptation.

## Planned Experiments

A simple Pong environment is planned as an initial testbed for evaluating the network's adaptive capabilities.

The network will receive limited sensory information, such as the ball's position, rather than explicitly provided features like velocity. The aim is to investigate whether temporal dynamics, synaptic plasticity, and adaptive connectivity can support the emergence of useful internal representations and task-related behavior.

This experiment is still at the planning stage. Its outcome is uncertain, and the learning mechanisms required to support it have not yet been implemented.

## Project Status

This project is under active development. The core simulation components and basic network connectivity have been implemented, while learning mechanisms and experimental environments remain in development.

The framework is intended to evolve as different biological learning principles and network architectures are investigated.

## License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.

Copyright 2026 Ilias Chatzis.
