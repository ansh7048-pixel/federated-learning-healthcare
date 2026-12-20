# Federated Learning for Healthcare - Academic / Practice Project

> Complex trending-topic practice project for learning privacy-preserving ML. Synthetic/sample data only - no real patient data.

## Overview
Multiple hospitals train a shared disease-prediction model without sharing patient data: each hospital trains locally and only model updates are aggregated centrally (FedAvg).

## Problem
Healthcare data is sensitive and siloed across hospitals. Centralising it creates privacy and compliance risks, but small local datasets give weak models.

## Features
- Simulated hospital clients with local datasets
- Local training with PyTorch concepts
- FedAvg aggregation of model weights
- Privacy discussion: differential privacy and secure aggregation concepts
- Accuracy comparison: local vs federated vs centralised
- Communication-round tracking

## Tech stack
Python, PyTorch, Flower (flwr) concepts, scikit-learn, pandas

## Architecture
Hospital clients (local data, local training) -> weight updates -> central aggregator (FedAvg) -> global model redistributed -> repeat rounds. federated.py sketches FedAvg.

## Setup
1. Clone the repository.
2. Run aggregation demo: python federated.py
3. For the full version: pip install flwr torch, then start server and client scripts with sample data partitions.

## Future scope
- Differential privacy noise and secure aggregation
- Non-IID data handling across hospitals
- Federated medical imaging models
