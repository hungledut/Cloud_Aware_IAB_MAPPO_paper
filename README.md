## Cloud-Aware Multi-UAV Deployment in FSO-Based Integrated Access and Backhaul Networks via MAPPO

This repository is the implementation of [Cloud-Aware Multi-UAV Deployment in FSO-Based Integrated Access and Backhaul Networks via MAPPO](https://ieeexplore.ieee.org/document/11859841) paper. This work has been published in *"IEEE Transactions on Cognitive Communications and Networking"* 

### Proposed MAPPO-based framework
<p align="center">
  <img src="figures/CTDE-based_MADRL_framework.png" alt="framework" width="750">

### Create needed folder before training
We need to create needed folder before training: <br>
- [data_train](data_train): to save your reward each episode <br>
- [for_saving_model](for_saving_model): to save your model during training <br>
- [model](model): to put the model that we want to run simulation <br>
- [runs](runs): to create a tensorboard

### Repository structure
- [replay_buffer.py](replay_buffer.py), [normalization.py](normalization.py), [mappo_model.py](mappo_model.py), [mappo_runner.py](mappo_runner.py): MAPPO with CTDE model code <br>
- [environment.py](environment.py): Our mixed FSO/RF Non-terrestrial network environment <br>
- [arguments.py](arguments.py): To adjust parameters
- [MAPPO_train.py](MAPPO_train.py): Train model
- [MAPPO_test.py](MAPPO_test.py): Test model

### Important functions in [environment.py](environment.py):
- `users_inside_UAV_coverage()`: Calculate the set of users within the UAVs' coverage
- `user_association_algo()`: User association algorithm
- `generate_cloud_matrix()`,`heatmap_CLWC()`: To generate the full cloud map
- `generate_cloud_moving_direction()`: To generate the sequence of cloud moving directions
- `update_zenith_angle()`: To update zenith angle
- `users_markov()`: User Gauss-Markov mobility model 
- `step()`,`reset()`: Step and reset the network enrivonment
- `plot()`: Plot the environment 

### Train MAPPO model 🤖 
Train with considering cloud
~~~
py MAPPO_train.py --consider_cloud 1
~~~
Train without considering cloud
~~~
py MAPPO_train.py --consider_cloud 0
~~~

### Test model🌗
Test with considering cloud
~~~
py MAPPO_test.py --episode_limit 900 --consider_cloud 1 --testing 1
~~~
Test without considering cloud
~~~
py MAPPO_test.py --episode_limit 900 --consider_cloud 0 --testing 1
~~~

### Citation
```bibtex
@ARTICLE{hungmappo2026,
  author={Le, Hung V. and Le, Hoang D. and Dao, Duy-Tuan and Pham, Anh T.},
  journal={IEEE Transactions on Cognitive Communications and Networking}, 
  title={Cloud-Aware Multi-UAV Deployment in FSO-Based Integrated Access and Backhaul Networks via MAPPO}, 
  year={2026},
  volume={},
  number={},
  pages={1-1},
  keywords={Integrated access and backhaul networks;free-space optics;optimization;deep reinforcement learning},
  doi={10.1109/TCCN.2026.3766186}}

```

<!-- ### Simulation 
<p align="center">
  <img src="figures/UAV_animation.gif" alt="framework" width="500">
</p> -->
