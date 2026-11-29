# Wikipedia-LLM

## Summary
The goal of this project is to measure how using MPI and CUDA can accelerate the training of a large language model. 

We will implement a small generative pre-trained transformer and train it on a dataset consisting of text from Wikipedia articles. We will then train the model using a serial implementation and various parallelized implementations. Finally, we will evaluate and compare the performance of each implementation on the same workload.

## Evaluation plan

The four implementations (Serial, MPI only, CUDA only, MPI+CUDA) will be evaluated on the following metrics:

Training time: wall clock time elapsed to complete training
Speed up: measures performance improvement from parallelization
Throughput: number of training tokens processed per second
Scalability: evaluate performance with increasing amounts of processes
Training loss: verify model correctness

Identical model configurations and training data will be used across implementations. Results will be presented in tables and visualized using appropriate charts and graphs.
