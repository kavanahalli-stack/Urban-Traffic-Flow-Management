# Urban Traffic Flow Management System using Microscopic Simulation and Knowledge Graph Embedding

Final-Year B.Tech CSE (Data Science) Major Project

## Project Objectives

1. To develop a Dynamic Knowledge Graph for real-time traffic condition representation.
2. To develop an Uncertainty-Aware LSTM model for reliable traffic travel-time prediction.
3. To develop a Multi-Objective Route Optimization method using travel time, congestion, waiting time, and Knowledge Graph information.
4. To develop an Explainable Route Recommendation system that provides reasons for the selected route.

## System Architecture Overview

```
Traffic Data / SUMO 
  → Dynamic Knowledge Graph 
  → Uncertainty-Aware LSTM 
  → Travel-Time Prediction + Uncertainty 
  → Multi-Objective Route Optimization 
  → Route Selection 
  → Explainable Route Recommendation 
  → Frontend Dashboard
```

## Project Structure

- `backend/`: FastAPI backend, knowledge graph, prediction, optimization, and explainability modules.
- `frontend/`: Modern web interface and interactive visualization dashboard.
- `simulation/`: SUMO microscopic simulation network, routes, scenarios, and outputs.
- `datasets/`: Processed simulation runs and training datasets.
- `results/`: Evaluation graphs, prediction uncertainty plots, and benchmarking reports.
- `docs/`: Project documentation, reports, and architecture specifications.

## Objective Implementation Status

- [x] **Objective 1:** Dynamic Knowledge Graph for real-time traffic condition representation (Completed & Tested)
- [x] **Objective 2:** Uncertainty-Aware LSTM model for reliable travel-time prediction (Completed & Tested)
- [x] **Objective 3:** Multi-Objective Route Optimization using travel time, congestion, waiting time, and Knowledge Graph information (Completed & Tested)
- [x] **Objective 4:** Explainable Route Recommendation system that provides reasons for the selected route (Completed & Tested)


