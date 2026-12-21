from operator import index
import numpy as np
import math
import gymnasium as gym
from scipy.special import erf, erfc
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import random
from scipy.integrate import quad
from matplotlib import cm
from matplotlib.colors import ListedColormap

class network_env(gym.Env):
    def __init__(self,
            users = 200,
            uavs = 3,
            v0 = 15,
            tau = 1,
            size = 1500,
            P_FSO = 0.002, # (W)
            B_FSO = 3e9, # (Hz)
            noise_power_FSO = 1.2e-3, # (W)
            lambda_ = 1550e-9, # (m)
            P_UAV = 10, # (W)
            B_RF = 600e6, # (Hz)
            r_th = 600e6, # (bps)
            h_UAV = 250, 
            h_HAP = 20000,
            UAV_coverage = 250, 
            max_step = 300,
            grid_num = 10,
            ###### Path Loss ######
            f_c = 2e9,
            a_ = 9.61,
            b_ = 0.16,
            ep_LoS = 1,
            ep_NLoS = 20,
            c_ = 3e8,# light's velocity
            ##### Gauss markov mobility model #####
            user_moving_percent = 0.2,
            ###### Cloud ######
            Nc = 250, # (cm^-3)
            Hcl = 2e3, # (km)
            cloud_moving_step = 5, # default = 10 (m/s)
            grid_num_cloud = 6,
            ###### Reward parameters ######
            c1 = 5.56e-9,
            c2 = 1.67e-8,
            w = 0.3,
            p = 0.5,
            ###### Atmospheric turbulence ######
            v_wind = 21, # (m/s)
            C2n_0 = 1e-13,
            ###### Pointing error ##############
            diver_angle = 1e-3, # divergence angle
            a_D = 0.05, # (cm) UAV aperture radius
            consider_cloud = True,
            drl_type = "multi-agent",
            testing = False, # Training or Testing
            ):
        

        self.users = users
        self.uavs = uavs
        self.v0 = v0
        self.size = size
        self.tau = tau
        self.max_step = 900
        self.grid_num = 10
        self.grid_size = self.size/self.grid_num
        self.heatmap_users = np.zeros((self.grid_num,self.grid_num))
        self.v_0 = v0
        self.tau = tau
        self.users_location = np.clip(np.random.normal(loc=self.size/2, scale=300, size=(2, self.users)),0,1999)
        self.uavs_location = np.random.uniform(low=0, high=self.size, size=(2, self.uavs))
        self.hap_location = np.array([[self.size/2],[self.size/2]])
        self.heatmap_users = np.zeros((self.grid_num,self.grid_num))
        self.heatmap_UAV0 = np.zeros((self.grid_num,self.grid_num))
        self.heatmap_UAV1 = np.zeros((self.grid_num,self.grid_num))
        self.heatmap_UAV2 = np.zeros((self.grid_num,self.grid_num))   

        self.satisfied_users = np.zeros(self.users)
        # Backhaul link
        self.P_FSO = P_FSO
        self.B_FSO = B_FSO
        self.noise_power_FSO = noise_power_FSO
        self.C_FSO = np.zeros(self.uavs)
        self.lambda_ = lambda_
        self.zenith_angle = np.zeros(self.uavs)
        # Access link
        self.P_UAV = P_UAV
        self.B_RF = B_RF 
        self.noise_power = 9e-14
        self.r_th = r_th
        self.f_c = f_c
        self.a_ = a_
        self.b_ = b_
        self.ep_LoS = ep_LoS
        self.ep_NLoS = ep_NLoS
        self.c_ = c_ 
        # Reward
        self.c1 = c1
        self.c2 = c2
        self.w = w
        self.p = p

        self.h_UAV = h_UAV
        self.h_HAP = h_HAP
        self.UAV_coverage = UAV_coverage

        self.max_step = max_step
        self.grid_num = grid_num



        self._action_to_direction = {
            0: np.array([0, 0]),  # remain stationary
            1: np.array([0,self.v_0*self.tau]),  # up
            2: np.array([-self.v_0*self.tau, 0]),  # left
            3: np.array([0, -self.v_0*self.tau]),  # down
            4: np.array([self.v_0*self.tau, 0]),  # right
        }

        ###### Gauss-Markov Mobility for User Moving ###############
        self.s_markov = np.zeros(self.users)
        self.d_markov = np.zeros(self.users)
        self.s_mean = 0.67
        self.d_mean = 90* (180/np.pi) # convert to radian
        self.al = 0.5 
        self.random_user_list = random.sample(list(range(self.users)), 20)
        self.user_moving_percent = user_moving_percent
        ###### Cloud attenuation ##########
        self.Nc = Nc 
        self.Hcl = Hcl
        self.full_cloud = 0 #CLWC map
        self.CLWC = 0
        self.heatmap_of_CLWC = 0
        self.cloud_moving_step = cloud_moving_step # if =0.1 -> 1 step = 10 cloud step 
        self.grid_num_cloud = grid_num_cloud
        self.grid_size_cloud = self.size/self.grid_num_cloud
        self.cloud_range = int(1/self.cloud_moving_step * self.max_step)
        self.cloud_step_x = 0
        self.cloud_step_y = 0
        self.cloud_moving_direction = 0

        self.step_ = 0
        ###
        self.O_UAV0 = 0
        self.O_UAV1 = 0
        self.O_UAV2 = 0

        #### UAV behavior ####

        self.UAV0_behavior = np.zeros((2, self.max_step))
        self.UAV1_behavior = np.zeros((2, self.max_step))
        self.UAV2_behavior = np.zeros((2, self.max_step))

        ###### Atmospheric turbulence ######
        self.v_wind = v_wind
        self.C2n_0 = C2n_0

        ###### Pointing error ##############
        self.w_0R = 2*self.lambda_/(np.pi*diver_angle)
        self.F0 = 500 # radius of curvature
        self.a_D = a_D # UAV aperture radius

        self.consider_cloud = consider_cloud
        self.drl_type = drl_type
        self.action_space = gym.spaces.Discrete(5)
        self.R_UAV = np.array([0,0,0])
        self.testing = testing
        self.uav_user_connection = 0

    def users_markov(self,random_user_list):
        s_random = np.random.normal(0, 1)
        d_random = np.random.normal(0, 45)
        self.s_markov = self.al*self.s_markov + (1-self.al)*self.s_mean + math.sqrt(1-self.al**2)*s_random
        self.d_markov = self.al*self.d_markov + (1-self.al)*self.d_mean + math.sqrt(1-self.al**2)*d_random
        for i in random_user_list:
            self.users_location[0,i] += self.s_markov[i]*math.cos(self.d_markov[i])
            self.users_location[1,i] += self.s_markov[i]*math.sin(self.d_markov[i])
        self.users_location = np.clip(self.users_location,0,self.size)

    def update_zenith_angle(self):
        for i in range(self.uavs):
            self.zenith_angle[i] = np.arctan(np.linalg.norm(self.uavs_location[:,i] - self.hap_location[:,0])/self.h_HAP)

    def cloud_attenuation(self, UAV_i):

        ###### Update current cloud map ####
        if self.cloud_moving_direction[self.step_] == 0:
            self.cloud_step_x += 1
        elif self.cloud_moving_direction[self.step_] == 1:
            self.cloud_step_x -= 1
        elif self.cloud_moving_direction[self.step_] == 2:
            self.cloud_step_y += 1
        else:
            self.cloud_step_y -= 1

        
        self.cloud_step_x = np.clip(self.cloud_step_x,0,self.max_step)
        self.cloud_step_y = np.clip(self.cloud_step_y,0,self.max_step)
        start_x = self.cloud_step_x*self.cloud_moving_step
        start_y = self.cloud_step_y*self.cloud_moving_step

        self.CLWC = self.full_cloud[int(start_x):int(start_x + self.size),int(start_y):int(start_y + self.size)]
        self.heatmap_of_CLWC = self.heatmap_of_matrix(self.CLWC)
        ########################################
        x_axis = int(np.clip(self.uavs_location[1,UAV_i],0,self.size-1))
        y_axis = int(np.clip(self.uavs_location[0,UAV_i],0,self.size-1))
        CLWC_ = self.CLWC[x_axis, y_axis]*1e-3 # convert mg/m^3 into g/m^3
        V = 1.002/(self.Nc*CLWC_)**0.6473
        # print(CLWC_)
        epsilon = 0
        if V > 50:
            epsilon = 1.6
        elif 6 < V and V <= 50:
            epsilon = 1.3
        elif 1 < V and V <= 6:
            epsilon = 0.16*V + 0.34
        elif 0.5 < V and V <= 1:
            epsilon = V - 0.5
        else:
            elsilon = 0

        B_dB = (3.91/V) * (self.lambda_*1e9/550)**(-epsilon)
        B = B_dB/(10**4 * math.log10(math.e))
        sec_eR = 1/(math.cos(self.zenith_angle[UAV_i]))
        cloud_gain = np.exp(-B*self.Hcl*sec_eR)
        return cloud_gain
    
    ################## Atmospheric turbulence ###################
    def rytov_integrand(self, h):
        return (0.00594*(self.v_wind/27)**2 * (h* 1e-5)**10 * np.exp(-h/1000) + 2.7e-16 * np.exp(-h/1500) + self.C2n_0*np.exp(-h/100)) * (h - self.h_UAV)**(5/6)
    def get_rytov_square(self, UAV_i):
        k_wave = 2*np.pi/self.lambda_
        term1 = 2.25*k_wave**(7/6)* 1/np.cos(self.zenith_angle[UAV_i])**(11/6)
        term2 = quad(self.rytov_integrand, self.h_UAV, self.h_HAP)[0]
        rytov_2 = term1 * term2
        return rytov_2
    def turbulence_pdf(self,h_a, Rytov):
        return 1/(np.sqrt(2*np.pi) * Rytov * h_a) * np.exp(-1/2*((np.log(h_a) + Rytov**2/2)/Rytov)**2)
    def get_h_turbulence_pdf(self, Rytov):
        return quad(self.turbulence_pdf, 0, 1, args=(Rytov))[0]
    
    ################## Pointing error ###################
    def varphi_Dmod_and_A_Dmod(self, UAV_i):
        k_wave = 2*np.pi/self.lambda_
        L_R_D = (self.h_HAP - self.h_UAV)*(1/np.cos(self.zenith_angle[UAV_i])) # sec = 1/cos
        w_L_R_D = self.w_0R*np.sqrt((1 - L_R_D/self.F0)**2 + (2*L_R_D/(k_wave*self.w_0R**2))**2)
        G_d = 1
        w_Le_R_D = w_L_R_D*np.sqrt(1+G_d)
        v_RD = np.sqrt(np.pi/2) * self.a_D/w_Le_R_D
        A0_RD = math.erf(v_RD)
        w_Le_R_D_eq = np.sqrt(w_Le_R_D**2 * (np.sqrt(np.pi)*math.erf(v_RD))/(2*v_RD*np.exp(-v_RD**2)))
        mu_Ux, mu_Uy = 0,0
        mu_Dx, mu_Dy = 0,0
        sigma_Ux, sigma_Uy = 1,1 
        theta_Rsx, theta_Rsy = 30e-6, 30e-6 # jitter angles
        sigma_Rsx, sigma_Rsy = theta_Rsx*L_R_D, theta_Rsy*L_R_D

        sigma_Dx = np.sqrt(sigma_Ux**2 + sigma_Rsx**2)
        sigma_Dy = np.sqrt(sigma_Uy**2 + sigma_Rsy**2)

        varphi_Dx = w_Le_R_D_eq/(2*sigma_Dx)
        varphi_Dy = w_Le_R_D_eq/(2*sigma_Dy)

        sigma_Dmod = np.sqrt(((3*mu_Ux**2 * sigma_Dx**4 + 3*mu_Uy**2 * sigma_Dy**4 + sigma_Dx**6 + sigma_Dy**6)/2)**(1/3))
        varphi_Dmod = w_Le_R_D_eq/(2*sigma_Dmod)
        A_Dmod = A0_RD*np.exp(1/(varphi_Dmod**2) - 1/(2*varphi_Dx**2) - 1/(2*varphi_Dy**2) - mu_Dx**2/(2*sigma_Dx**2 * varphi_Dx**2) - mu_Dy**2/(2*sigma_Dy**2 * varphi_Dy**2))
        return varphi_Dmod, A_Dmod
    
    def pointing_error(self, h_p, varphi_Dmod, A_Dmod):
        return varphi_Dmod**2/(A_Dmod)**(varphi_Dmod**2) * (h_p)**(varphi_Dmod**2 - 1)
    
    ############### channel gain ################################
    # def h_mean_integrand(self, h, phi_m, A_m, h_l, mu, Rytov):
    #     h = np.array(h)
    #     return phi_m**2*h**(phi_m**2 - 1) / (2*(A_m * h_l)**(phi_m**2)) * erfc((np.log(h / A_m / h_l) + mu) / (np.sqrt(2) * Rytov)) * np.exp(0.5 * Rytov**2 * phi_m**2 * (1 + phi_m**2))

    def get_h_pointing_error(self, varphi_Dmod, A_Dmod):
        return quad(self.pointing_error, 0, A_Dmod, args=(varphi_Dmod,A_Dmod))[0]
    
    #############################################################
    def distance_UAVs_users(self):
        d_UAV = np.zeros((self.uavs,self.users))
        for k in range(self.uavs):
            for n in range(self.users):
                d_UAV[k,n] = np.linalg.norm(self.users_location[:,n] - self.uavs_location[:,k])
        return d_UAV
    
    def distance_HAP_users(self):
        d_HAP = np.zeros((1, self.users))
        for n in range(self.users):
            d_HAP[0,n] = np.linalg.norm(self.users_location[:,n] - self.hap_location[:,0])
        return d_HAP 
    
    def users_inside_UAV_coverage(self,d_UAV):
        # UAV Coverage
        connect_tem = np.zeros((self.uavs,self.users))
        d_argmin = np.argmin(d_UAV, axis=0) # Calcute the closest pair of UAV and User
        for n in range(self.users):
            argmin = d_argmin[n] # UAV closest to User
            if d_UAV[argmin,n] <= self.UAV_coverage :   # if < 400 (m) -> connect , may be connected to multiple UAVs
                connect_tem[argmin,n] = 1
        return connect_tem
    
    def path_loss_UAV(self,d_UAV):
        eta_LoS = 20 * np.log10(4*np.pi*self.f_c*np.sqrt(d_UAV**2 + self.h_UAV**2)/self.c_) + self.ep_LoS
        eta_NLoS = 20 * np.log10(4*np.pi*self.f_c*np.sqrt(d_UAV**2 + self.h_UAV**2)/self.c_) + self.ep_NLoS
        elevation_angle = np.arctan(self.h_UAV/d_UAV)
        temp = 1 + self.a_*np.exp(-self.b_*(elevation_angle - self.a_))
        P_LoS = 1/temp
        gain = P_LoS*eta_LoS + (1-P_LoS)*eta_NLoS
        return gain
    
    def path_loss_HAP(self,d_HAP):
        eta_LoS = 20 * np.log10(4*np.pi*self.f_c*np.sqrt(d_HAP**2 + self.h_HAP**2)) + self.ep_LoS
        eta_NLoS = 20 * np.log10(4*np.pi*self.f_c*np.sqrt(d_HAP**2 + self.h_HAP**2)) + self.ep_NLoS
        elevation_angle = np.arctan(self.h_HAP/d_HAP)
        temp = 1 + self.a_*np.exp(-self.b_*(elevation_angle - self.a_))
        P_LoS = 1/temp
        gain = P_LoS*eta_LoS + (1-P_LoS)*eta_NLoS
        return gain

    def users_inside_UAV_coverage(self,d_UAV):
        # UAV Coverage
        connect_tem = np.zeros((self.uavs,self.users))
        for k in range(self.uavs):
            for n in range(self.users):
                if d_UAV[k,n] <= self.UAV_coverage :   # if < 400 (m) -> connect , may be connected to multiple UAVs
                    connect_tem[k,n] = 1
        return connect_tem

    def user_association_algo(self,R_RF,connect_tem):

        user_connection = np.concatenate((connect_tem,np.zeros((1,self.users))), axis=0) # add HAP row

        for i in range(user_connection.shape[1]):
            # print(np.sum(connect_tem[:3,i]))
            if np.sum(connect_tem[:,i]) > 0:
                user_connection[3,i] = 1

        R_RF_connected = user_connection*R_RF
        C_FSO_tem = self.C_FSO.copy()
        R_UAV = np.zeros(self.uavs) # Total data rate provided by each 
        
        total_users_within_coverage = np.sum(user_connection[3,:])
        total_users_served = 0
        while total_users_served < total_users_within_coverage: # keep allocating users until no backhaul capacity or no more users within coverage
            total_users_served += 1
            index = np.argmax(R_RF_connected) # index of the max data rate
            uav_hap_id, user_id = np.unravel_index(index, R_RF_connected.shape) # row: UAV index, col: user index

            if uav_hap_id != 3 and C_FSO_tem[uav_hap_id] > R_RF_connected[uav_hap_id,user_id]:
                self.satisfied_users[user_id] = 1 # mark this user as served by UAV
                C_FSO_tem[uav_hap_id] -= R_RF_connected[uav_hap_id,user_id] # update remaining backhaul capacity
                R_UAV[uav_hap_id] += R_RF_connected[uav_hap_id,user_id] # update total data rate of this UAV
                for i in range(self.uavs + 1): # remove this user from other UAVs' coverage as well as this UAV
                    R_RF_connected[i,user_id] = 0  
                user_connection[:,user_id] = 0
                user_connection[uav_hap_id,user_id] = 1 # keep this connection  
            elif uav_hap_id != 3 and C_FSO_tem[uav_hap_id] <= R_RF_connected[uav_hap_id,user_id]: # this UAV cannot serve any more users and this user is served by HAP
                for i in range(self.uavs + 1): # remove this user from other UAVs' coverage as well as this UAV
                    R_RF_connected[i,user_id] = 0
                # C_FSO_tem[uav_hap_id] = 0 
                user_connection[:,user_id] = 0
                user_connection[3,user_id] = 1 # keep this connection
                continue # this UAV cannot serve any more users
            else: # this user is served by HAP
                for i in range(self.uavs + 1): # remove this user from other UAVs' coverage as well as this UAV
                    R_RF_connected[i,user_id] = 0
                user_connection[:,user_id] = 0
                user_connection[3,user_id] = 1 # keep this connection
                continue # HAP can serve unlimited users

        return R_UAV, user_connection

    def step(self,actions):
        ########################### Reset each step ##################################################
        # self.satisfied_users = np.zeros(self.users)
        self.heatmap_users = np.zeros((self.grid_num,self.grid_num))
        self.heatmap_UAV0 = np.zeros((self.grid_num,self.grid_num))
        self.heatmap_UAV1 = np.zeros((self.grid_num,self.grid_num))
        self.heatmap_UAV2 = np.zeros((self.grid_num,self.grid_num))

        self.users_markov(self.random_user_list) # Gauss-Markov mobility model for User moving
        self.update_zenith_angle()
        self.satisfied_users = np.zeros(self.users)

        ################################# UAVs take the actions ################################################
        for (action,k) in zip(actions,range(self.uavs)):
            self.uavs_location[:,k] += self._action_to_direction[action]

        self.uavs_location = np.clip(self.uavs_location, 0,self.size) # Restrict UAVs' coordinates

        ################################ BACKHAUL LINKS ########################################################
        #### Cloud Attenuation 
        cloud_gain = []
        for UAV_i in range(self.uavs):
            cloud_gain.append(self.cloud_attenuation(UAV_i))

        # Just not considering cloud when training. For testing, we have to include cloud
        if self.consider_cloud == False and self.testing == False:
            cloud_gain = [1,1,1]
        #### Atmospheric turbulence 
        rytov_square = []
        for UAV_i in range(self.uavs):
            rytov_square.append(self.get_rytov_square(UAV_i))

        rytov = np.sqrt(rytov_square)

        turbulence_gain = []
        for UAV_i in range(self.uavs):
            turbulence_gain.append(self.get_h_turbulence_pdf(rytov[UAV_i]))
        
        varphi_Dmod, A_Dmod = [], []
        for UAV_i in range(self.uavs):
            varphi_Dmod.append(self.varphi_Dmod_and_A_Dmod(UAV_i)[0])
            A_Dmod.append(self.varphi_Dmod_and_A_Dmod(UAV_i)[1])
        
        pointing_error_gain = []
        for UAV_i in range(self.uavs):
            pointing_error_gain.append(self.get_h_pointing_error(varphi_Dmod[UAV_i],A_Dmod[UAV_i]))

        #### FSO Capacity
        for UAV_i in range(self.uavs):
            SNR = self.P_FSO * (cloud_gain[UAV_i] * turbulence_gain[UAV_i] * pointing_error_gain[UAV_i])/self.noise_power_FSO
            self.C_FSO[UAV_i] = self.B_FSO*math.log2(1+SNR)

        ################################ ACCESS LINKS ##########################################################
        d_UAV = self.distance_UAVs_users()
        d_HAP = self.distance_HAP_users()
        gain_UAV = self.path_loss_UAV(d_UAV)
        gain_HAP = self.path_loss_HAP(d_HAP)

        #### RF Capacity
        R_RF = self.B_RF/self.users * np.log2(1 + self.P_UAV*10**(-gain_UAV/10)/self.noise_power)

        P_HAP_RF = 10 # (W)
        R_HAP = self.B_RF/self.users * np.log2(1 + P_HAP_RF*10**(-gain_HAP/10)/self.noise_power)

        R_all = np.concatenate((R_RF,R_HAP), axis=0) # shape = (4, users)
        ################################ USER ASSOCIATION ######################################################
        connect_tem = self.users_inside_UAV_coverage(d_UAV)
        self.R_UAV, self.uav_user_connection = self.user_association_algo(R_all,connect_tem)

        ##################### Heat map of Users ###########################
        users_list = []
        for i in range(self.users):
            users_list.append([self.users_location[0,i],self.users_location[1,i]])

        if len(users_list) > 0:
            for i in range(len(users_list)):
                x = int(abs(users_list[i][0]-1)//self.grid_size) # avoid user in border
                y = int(abs(users_list[i][1]-1)//self.grid_size)
                self.heatmap_users[x,y] += 1

        users_list_0 = []
        for i in range(self.users):
            if connect_tem[0,i] == 1:
                users_list_0.append([self.users_location[0,i],self.users_location[1,i]])
        if len(users_list_0) > 0:
            for i in range(len(users_list_0)):
                x = int(abs(users_list_0[i][0]-1)//self.grid_size) # avoid user in border
                y = int(abs(users_list_0[i][1]-1)//self.grid_size)
                self.heatmap_UAV0[x,y] += 1

        users_list_1 = []
        for i in range(self.users):
            if connect_tem[1,i] == 1:
                users_list_1.append([self.users_location[0,i],self.users_location[1,i]])
        if len(users_list_1) > 0:
            for i in range(len(users_list_1)):
                x = int(abs(users_list_1[i][0]-1)//self.grid_size) # avoid user in border
                y = int(abs(users_list_1[i][1]-1)//self.grid_size)
                self.heatmap_UAV1[x,y] += 1
        
        users_list_2 = []
        for i in range(self.users):
            if connect_tem[2,i] == 1:
                users_list_2.append([self.users_location[0,i],self.users_location[1,i]])

        if len(users_list_2) > 0:
            for i in range(len(users_list_2)):
                x = int(abs(users_list_2[i][0]-1)//self.grid_size) # avoid user in border
                y = int(abs(users_list_2[i][1]-1)//self.grid_size)
                self.heatmap_UAV2[x,y] += 1

        ########################################## REWARDS ######################################################
        #### Penalty for local reward ###########
        overlap = np.zeros(self.uavs)
        if np.linalg.norm(self.uavs_location[:,0] - self.uavs_location[:,1]) < 2*self.UAV_coverage:
            overlap[0] = 1
        if np.linalg.norm(self.uavs_location[:,1] - self.uavs_location[:,2]) < 2*self.UAV_coverage:
            overlap[1] = 1
        if np.linalg.norm(self.uavs_location[:,0] - self.uavs_location[:,2]) < 2*self.UAV_coverage:
            overlap[2] = 1
        n_c = np.zeros(self.uavs)
        n_c[0] += overlap[0] + overlap[2]
        n_c[1] += overlap[0] + overlap[1]
        n_c[2] += overlap[1] + overlap[2]
        #########################################

        r_local = np.zeros(self.uavs)
        for UAV_i in range(self.uavs):
            if self.R_UAV[UAV_i] >= self.r_th:
                r_local[UAV_i] = self.c2*np.sqrt(self.R_UAV[UAV_i]*self.C_FSO[UAV_i]) - n_c[UAV_i]*self.p 
            else:
                r_local[UAV_i] = self.c2*np.sqrt(self.R_UAV[UAV_i]*self.C_FSO[UAV_i]) - 1 - n_c[UAV_i]*self.p 

        r_glob = 0
        if self.R_UAV[0] >= self.r_th and self.R_UAV[1] >= self.r_th and self.R_UAV[2] >= self.r_th:
            r_glob = self.c1*np.sum(np.sqrt(self.R_UAV*self.C_FSO)) 
        else:
            r_glob = self.c1*np.sum(np.sqrt(self.R_UAV*self.C_FSO)) - 1

        if self.drl_type == "multi-agent":
            r_UAV0 = self.w*r_glob + (1 - self.w)*r_local[0]
            r_UAV1 = self.w*r_glob + (1 - self.w)*r_local[1]
            r_UAV2 = self.w*r_glob + (1 - self.w)*r_local[2]
        else:
            r_UAV0 = r_local[0]
            r_UAV1 = r_local[1]
            r_UAV2 = r_local[2]
 
        ##################################### OBSERVATIONS ######################################################
        if self.drl_type == "multi-agent":
            self.O_UAV0 = np.concatenate((self.uavs_location[:,0],self.uavs_location[:,1],self.uavs_location[:,2],np.reshape(self.heatmap_UAV0,self.grid_num**2),np.reshape(self.heatmap_users,self.grid_num**2)))
            self.O_UAV1 = np.concatenate((self.uavs_location[:,1],self.uavs_location[:,0],self.uavs_location[:,2],np.reshape(self.heatmap_UAV1,self.grid_num**2),np.reshape(self.heatmap_users,self.grid_num**2)))
            self.O_UAV2 = np.concatenate((self.uavs_location[:,2],self.uavs_location[:,1],self.uavs_location[:,0],np.reshape(self.heatmap_UAV2,self.grid_num**2),np.reshape(self.heatmap_users,self.grid_num**2)))
        else:
            self.O_UAV0 = np.concatenate((self.uavs_location[:,0],np.reshape(self.heatmap_UAV0,self.grid_num**2),np.reshape(self.heatmap_users,self.grid_num**2)))
            self.O_UAV1 = np.concatenate((self.uavs_location[:,1],np.reshape(self.heatmap_UAV1,self.grid_num**2),np.reshape(self.heatmap_users,self.grid_num**2)))
            self.O_UAV2 = np.concatenate((self.uavs_location[:,2],np.reshape(self.heatmap_UAV2,self.grid_num**2),np.reshape(self.heatmap_users,self.grid_num**2)))

                                         
        if self.consider_cloud == True:
            self.O_UAV0 = np.concatenate((self.O_UAV0,np.reshape(self.heatmap_of_CLWC,self.grid_num_cloud**2)))
            self.O_UAV1 = np.concatenate((self.O_UAV1,np.reshape(self.heatmap_of_CLWC,self.grid_num_cloud**2)))
            self.O_UAV2 = np.concatenate((self.O_UAV2,np.reshape(self.heatmap_of_CLWC,self.grid_num_cloud**2)))


        self.STATE = np.concatenate((self.O_UAV0,self.O_UAV1,self.O_UAV2))

        #### UAV behavior ####
        self.UAV0_behavior[:,self.step_] = self.uavs_location[:,0]
        self.UAV1_behavior[:,self.step_] = self.uavs_location[:,1]
        self.UAV2_behavior[:,self.step_] = self.uavs_location[:,2]

        ################ UPDATE STEP!!!!! ######
        self.step_ += 1

        return [self.O_UAV0, self.O_UAV1, self.O_UAV2], [r_UAV0, r_UAV1, r_UAV2], self.R_UAV, self.C_FSO
    
    def reset(self):
        self.step_ = 0
        self.users_location = np.clip(np.random.normal(loc=self.size/2, scale=300, size=(2, self.users)),0,1999)
        self.uavs_location = np.zeros((2, self.uavs)) # self.k_means()
        self.hap_location = np.array([[self.size/2],[self.size/2]]) 
        self.R_UAV = np.array([0,0,0]) # total throughput
        #### heatmap #####
        self.heatmap_users = np.zeros((self.grid_num,self.grid_num))
        self.heatmap_UAV0 = np.zeros((self.grid_num,self.grid_num))
        self.heatmap_UAV1 = np.zeros((self.grid_num,self.grid_num))
        self.heatmap_UAV2 = np.zeros((self.grid_num,self.grid_num))
        ###############
        self.update_zenith_angle()
        self.satisfied_users = np.zeros(self.users)
        ##### Cloud #####
        self.cloud_moving_direction = self.generate_cloud_moving_direction(self.size + self.cloud_moving_step*self.max_step)
        generated_cloud = self.generate_cloud_matrix(self.size + self.cloud_moving_step*self.max_step, self.size + self.cloud_moving_step*self.max_step)
        self.full_cloud = self.heatmap_CLWC(generated_cloud)
        self.CLWC = self.full_cloud[0:self.size,0:self.size]
        self.heatmap_of_CLWC = self.heatmap_of_matrix(self.CLWC)
        self.cloud_step_x = 0
        self.cloud_step_y = 0
        ##### UAV behavior ####
        self.UAV0_behavior = np.zeros((2, self.max_step))
        self.UAV1_behavior = np.zeros((2, self.max_step))
        self.UAV2_behavior = np.zeros((2, self.max_step))

        ##################################### OBSERVATIONS ######################################################
        if self.drl_type == "multi-agent":
            self.O_UAV0 = np.concatenate((self.uavs_location[:,0],self.uavs_location[:,1],self.uavs_location[:,2],np.reshape(self.heatmap_UAV0,self.grid_num**2),np.reshape(self.heatmap_users,self.grid_num**2)))
            self.O_UAV1 = np.concatenate((self.uavs_location[:,1],self.uavs_location[:,0],self.uavs_location[:,2],np.reshape(self.heatmap_UAV1,self.grid_num**2),np.reshape(self.heatmap_users,self.grid_num**2)))
            self.O_UAV2 = np.concatenate((self.uavs_location[:,2],self.uavs_location[:,1],self.uavs_location[:,0],np.reshape(self.heatmap_UAV2,self.grid_num**2),np.reshape(self.heatmap_users,self.grid_num**2)))
        else:
            self.O_UAV0 = np.concatenate((self.uavs_location[:,0],np.reshape(self.heatmap_UAV0,self.grid_num**2),np.reshape(self.heatmap_users,self.grid_num**2)))
            self.O_UAV1 = np.concatenate((self.uavs_location[:,1],np.reshape(self.heatmap_UAV1,self.grid_num**2),np.reshape(self.heatmap_users,self.grid_num**2)))
            self.O_UAV2 = np.concatenate((self.uavs_location[:,2],np.reshape(self.heatmap_UAV2,self.grid_num**2),np.reshape(self.heatmap_users,self.grid_num**2)))
                                         
        if self.consider_cloud == True:
            self.O_UAV0 = np.concatenate((self.O_UAV0,np.reshape(self.heatmap_of_CLWC,self.grid_num_cloud**2)))
            self.O_UAV1 = np.concatenate((self.O_UAV1,np.reshape(self.heatmap_of_CLWC,self.grid_num_cloud**2)))
            self.O_UAV2 = np.concatenate((self.O_UAV2,np.reshape(self.heatmap_of_CLWC,self.grid_num_cloud**2)))

        self.STATE = np.concatenate((self.O_UAV0,self.O_UAV1,self.O_UAV2))
        
        return [self.O_UAV0, self.O_UAV1, self.O_UAV2]

    
    def plot(self):
        ######################################### UAVs' colour ####
        #############################
        color_uav = ['red','green','blue']
        ######################################### For Visualization ################################

        ## Distance
        d_UAV = self.distance_UAVs_users()
        
        # plt.figure()
        plt.rcParams.update({'font.size': 14})
        # ###################################### Drawing Cloud #########################################
        x = np.linspace(0, self.size , self.CLWC.shape[1] + 1) 
        y = np.linspace(0, self.size , self.CLWC.shape[0] + 1)
        fig, ax = plt.subplots()

        # Lấy 80% đầu của cmap 'Greys' để làm màu nhạt
        greys_light = cm.get_cmap('Greys', 256)
        new_cmap = ListedColormap(greys_light(np.linspace(0, 0.7, 256)))
        # c = ax.pcolormesh(x, y, self.CLWC, cmap=new_cmap, shading='auto',vmin=0.0, vmax=np.max(self.full_cloud))
        c = ax.imshow(
        self.CLWC,
        cmap=new_cmap,
        origin='lower',                         # keep coordinates consistent
        extent=[0, self.size, 0, self.size],    # match axes to your size
        vmin=0.0,
        vmax=np.max(self.full_cloud)
        )
        # Gắn colorbar bên cạnh
        cb = plt.colorbar(c, ax=ax)
        cb.set_label('CLWC')

        ################################## UAVs' Coverage #############################################

        # Lấy axes hiện tại
        ax = plt.gca()
        # Vẽ hình tròn quanh điểm
        for UAV_i in range(self.uavs):
            ax.add_patch(Circle((self.uavs_location[0,UAV_i],self.uavs_location[1,UAV_i]), self.UAV_coverage, fill=False, color = color_uav[UAV_i], linewidth=1))
            plt.gca().set_aspect('equal')
        
        # Cài đặt giới hạn hiển thị
        plt.xlim(-50, self.size + 50)
        plt.ylim(-50, self.size + 50)

        ######### HAP  #############
        plt.scatter(self.hap_location[0,0],self.hap_location[1,0], label = 'HAP', marker = '*', color = 'yellow',linewidths=1,edgecolors='black',s=100)
        ######### UAVs ############
        for UAV_i in range(self.uavs):
            plt.scatter(self.uavs_location[0,UAV_i],self.uavs_location[1,UAV_i], label = 'UAV' + str(UAV_i+1), marker = ',', color = color_uav[UAV_i] ,linewidths=1,edgecolors='black',s=60)

        ######## Users ############
        connect_tem = self.users_inside_UAV_coverage(d_UAV)
        for user_i in range(self.users):
            if self.uav_user_connection[0,user_i] == 1 and self.satisfied_users[user_i] == 0:
                plt.scatter(self.users_location[0,user_i],self.users_location[1,user_i], marker = 'o', color = 'black',s=15)
            elif self.uav_user_connection[0,user_i] == 1 and self.satisfied_users[user_i] == 1:
                plt.scatter(self.users_location[0,user_i],self.users_location[1,user_i], marker = 'o', color = color_uav[0],s=15,edgecolors='black')
            elif self.uav_user_connection[1,user_i] == 1 and self.satisfied_users[user_i] == 0:
                plt.scatter(self.users_location[0,user_i],self.users_location[1,user_i], marker = 'o', color = 'black',s=15)
            elif self.uav_user_connection[1,user_i] == 1 and self.satisfied_users[user_i] == 1:
                plt.scatter(self.users_location[0,user_i],self.users_location[1,user_i], marker = 'o', color = color_uav[1],s=15,edgecolors='black')
            elif self.uav_user_connection[2,user_i] == 1 and self.satisfied_users[user_i] == 0:
                plt.scatter(self.users_location[0,user_i],self.users_location[1,user_i], marker = 'o', color = 'black',s=15)
            elif self.uav_user_connection[2,user_i] == 1 and self.satisfied_users[user_i] == 1:
                plt.scatter(self.users_location[0,user_i],self.users_location[1,user_i], marker = 'o', color = color_uav[2],s=15,edgecolors='black')
            else:
                plt.scatter(self.users_location[0,user_i],self.users_location[1,user_i], marker = 'o', color = 'black',s=15)


        plt.scatter(self.UAV0_behavior[0,:],self.UAV0_behavior[1,:], color = 'r', s=0.5)
        plt.scatter(self.UAV1_behavior[0,:],self.UAV1_behavior[1,:], color = 'g', s=0.5)
        plt.scatter(self.UAV2_behavior[0,:],self.UAV2_behavior[1,:], color = 'b', s=0.5)

        plt.xlabel('x(m)',fontsize=14)
        plt.ylabel('y(m)',fontsize=14)
        plt.xlim(0,self.size)
        plt.ylim(0,self.size)
        plt.legend()
        plt.tight_layout()
        if self.testing == True:
            plt.savefig("result.png")
        fig.savefig('result.png')
        plt.close()

    def generate_cloud_matrix(self,height, width, num_clouds=80, min_clwc=0.5, max_clwc=7.5): # default 500 clouds
        clwc_matrix = np.zeros((height, width))

        for _ in range(num_clouds):
        # Kích thước đám mây
            cloud_h = np.random.randint(800, 1000)
            cloud_w = np.random.randint(800, 1000)
        
        # Vị trí ngẫu nhiên cho đám mây
            top = np.random.randint(0, height - cloud_h)
            left = np.random.randint(0, width - cloud_w)
        
        # Tạo phân bố Gaussian cho CLWC trong đám mây
            y = np.linspace(-1, 1, cloud_h)
            x = np.linspace(-1, 1, cloud_w)
            xv, yv = np.meshgrid(x, y)
            gaussian = np.exp(-(xv**2 + yv**2) * 2)  # Hệ số 4 làm nó nhỏ gọn hơn

        # Scale về giá trị CLWC thực tế
            clwc = np.random.uniform(min_clwc, max_clwc) # range of each center of CLOUD 
            cloud_patch = clwc * gaussian

        # Chèn vào ma trận
            clwc_matrix[top:top+cloud_h, left:left+cloud_w] += cloud_patch

        clwc_matrix = np.clip(clwc_matrix,0.5,7.5)
        return clwc_matrix
    
    def heatmap_CLWC(self,full_cloud):
        matrix_reshaped = full_cloud.reshape(int(full_cloud.shape[0]/self.grid_size_cloud), int(self.grid_size_cloud) , int(full_cloud.shape[1]/self.grid_size_cloud), int(self.grid_size_cloud))
        full_cloud_heatmap = matrix_reshaped.mean(axis=(1, 3)) 
        scale = int(self.grid_size_cloud)
        CLWC_full = np.repeat(np.repeat(full_cloud_heatmap, scale, axis=0), scale, axis=1)
        return CLWC_full
    

    def heatmap_of_matrix(self,A):
        matrix_reshaped = A.reshape(self.grid_num_cloud, int(self.size/self.grid_num_cloud), self.grid_num_cloud, int(self.size/self.grid_num_cloud))
        return matrix_reshaped.mean(axis=(1, 3))
    def generate_cloud_moving_direction(self, length):
        from itertools import cycle

        # Define one full "pattern" of grouped blocks
        pattern = [
            (0, 100),   # 0 repeated 3 times
            (1, 10),   # 1 repeated 4 times
            (2, 100),   # 3 repeated 3 times
            (3, 10)    # 2 repeated 3 times
        ]

        N = length  # total desired length

        sequence = []
        for val, count in cycle(pattern):
            sequence.extend([val] * count)
            if len(sequence) >= N:
                sequence = sequence[:N]
                break
        return sequence

    def k_means(self):
        from sklearn.cluster import KMeans
        import numpy as np

        kmeans = KMeans(n_clusters=3, random_state=42)
        kmeans.fit(np.transpose(self.users_location))

        return np.transpose(kmeans.cluster_centers_)
    def get_full_cloud_map(self):
        plt.rcParams.update({'font.size': 16})
        plt.figure()
        x = np.linspace(0, self.full_cloud.shape[0] , self.full_cloud.shape[0]) 
        y = np.linspace(0, self.full_cloud.shape[1] , self.full_cloud.shape[1])
        fig, ax = plt.subplots()

        greys_light = cm.get_cmap('Greys', 256)
        new_cmap = ListedColormap(greys_light(np.linspace(0, 0.7, 256)))
        c = ax.pcolormesh(x, y, self.full_cloud, cmap=new_cmap, shading='auto',vmin=0.0, vmax=np.max(self.full_cloud))
        # Gắn colorbar bên cạnh
        cb = plt.colorbar(c, ax=ax)
        cb.set_label('CLWC')
        plt.savefig('full_cloud_map.png')

    def get_current_cloud_map(self):
        plt.rcParams.update({'font.size': 16})
        plt.figure()
        x = np.linspace(self.grid_size_cloud//2, self.size - self.grid_size_cloud//2, self.grid_num_cloud)
        y = np.linspace(self.grid_size_cloud//2, self.size - self.grid_size_cloud//2, self.grid_num_cloud)
        fig, ax = plt.subplots()

        greys_light = cm.Blues
        new_cmap = ListedColormap(greys_light(np.linspace(0, 0.7, 256)))
        c = ax.pcolormesh(x, y, self.heatmap_of_CLWC, cmap=new_cmap, shading='auto',vmin=0.0, vmax=np.max(self.full_cloud))
        # Gắn colorbar bên cạnh
        cb = plt.colorbar(c, ax=ax)
        cb.set_label('CLWC')
        plt.savefig('current_cloud_map.pdf')

    def get_heatmap_users(self):
        plt.rcParams.update({'font.size': 16})
        plt.figure()
        x = np.linspace(self.grid_size//2, self.size - self.grid_size//2, self.grid_num) 
        y = np.linspace(self.grid_size//2, self.size - self.grid_size//2, self.grid_num)
        fig, ax = plt.subplots()

        greys_light = cm.get_cmap('OrRd', 256)
        new_cmap = ListedColormap(greys_light(np.linspace(0, 1, 256)))
        c = ax.pcolormesh(x, y, self.heatmap_users, cmap=new_cmap, shading='auto',vmin=0.0, vmax=np.max(self.heatmap_users))
        # Gắn colorbar bên cạnh
        cb = plt.colorbar(c, ax=ax)
        cb.set_label('The number of users')
        plt.savefig('heatmap_users.pdf')