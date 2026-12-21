import torch
from mappo_model import MAPPO
from environment import network_env
from mappo_runner import Runner_MAPPO
from arguments import parse_args
import matplotlib.pyplot as plt
import numpy as np

if __name__ == '__main__':

    args = parse_args()
    runner = Runner_MAPPO(args, env_name="UAV network", number=1, seed=300, testing = True) # default seed = 300
    runner.agent_n.load_model("UAV network","1",args.consider_cloud)
    C_FSO_UAV0_list, C_FSO_UAV1_list, C_FSO_UAV2_list, R_UAV0_list, R_UAV1_list, R_UAV2_list = runner.run_episode_mpe()
    # C_FSO_list, R_UAV_list = np.array(C_FSO_list), np.array(R_UAV_list)
    plt.rcParams.update({'font.size': 16})
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True)

    # UAV0
    axes[0].grid()
    axes[0].plot(C_FSO_UAV0_list, label='Backhaul capacity of UAV1')
    axes[0].plot(R_UAV0_list, label='Data rate provided by UAV1', color='green')
    axes[0].set_xlabel('Time step', fontsize=16)
    axes[0].set_ylabel('Data Rate (bps)', fontsize=16)
    axes[0].legend(fontsize=16)

    # UAV1
    axes[1].grid()
    axes[1].plot(C_FSO_UAV1_list, label='Backhaul capacity of UAV2')
    axes[1].plot(R_UAV1_list, label='Data rate provided by UAV2', color='green')
    axes[1].set_xlabel('Time step', fontsize=16)
    axes[1].set_ylabel('Data Rate (bps)', fontsize=16)
    axes[1].legend(fontsize=16)

    # UAV2
    axes[2].grid()
    axes[2].plot(C_FSO_UAV2_list, label='Backhaul capacity of UAV3')
    axes[2].plot(R_UAV2_list, label='Data rate provided by UAV3', color='green')
    axes[2].set_xlabel('Time step', fontsize=16)
    axes[2].set_ylabel('Data Rate (bps)', fontsize=16)
    axes[2].legend(fontsize=16)

    plt.tight_layout()
    plt.savefig("UAV_throughput_combined.pdf")
    plt.show()
    plt.close()

    total_data_rate = np.array(R_UAV0_list) + np.array(R_UAV1_list) + np.array(R_UAV2_list) # total data rate provided by 3 UAVs
    np.save('total_data_rate'+str(runner.args.consider_cloud)+'.npy', total_data_rate)
    
    if runner.args.consider_cloud == True:
        np.save('MAPPO_data_rate_UAV0.npy', np.array(R_UAV0_list))
        np.save('MAPPO_data_rate_UAV1.npy', np.array(R_UAV1_list))
        np.save('MAPPO_data_rate_UAV2.npy', np.array(R_UAV2_list))

