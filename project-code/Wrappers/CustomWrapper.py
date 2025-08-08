from CybORG.Agents.SimpleAgents.BaseAgent import BaseAgent
from CybORG.Agents.Wrappers.BaseWrapper import BaseWrapper
from CybORG.Agents.Wrappers.TrueTableWrapper import TrueTableWrapper
from CybORG.Shared.Actions.Action import InvalidAction
from CybORG.CybORG import CybORG
from CybORG.Shared import Scenario
from stable_baselines3 import PPO
from copy import deepcopy
from prettytable import PrettyTable
from gym import spaces, Env
import numpy as np
import math
import inspect
import sys
import yaml

class CustomWrapper(Env,BaseWrapper): # class must inherit from gym.Env for OpenAI Gym compatibility
    """
    Wrapper that enables actions, observations and rewards for two agents to be 
    passed back and forth between the agents and the environment.
    """
    def __init__(self, scenario_file: str, fixed_agent: str, fixed_model_file: str, env: CybORG = None, 
                 agent: BaseAgent = None, max_episode_steps: int = 100, output_mode = "vector"):
        super().__init__(env, agent)
        env = TrueTableWrapper(env)
        self.env = env

        # BlueTableWrapper attributes
        self.baseline = None # required for _process_init_blue_obs()
        self.blue_info = {}

        # RedTableWrapper attributes
        self.red_info = {}
        self.known_subnets = set()
        self.step_counter = -1
        self.id_tracker = -1
        self.output_mode = output_mode
        self.success = None

        # Added attributes
        scenario_dict = self._parse_scenario(scenario_file)
        self.scenario = Scenario(scenario_dict)
        self.reward_range = (float('-inf'), float('inf')) # class must define reward_range for OpenAI Gym
        self.turn_num = 0
        self.max_ep_steps = max_episode_steps
        self.blue_vector_obs = None
        self.red_vector_obs = None
        self.possible_actions = None # from EnumActionWrapper, used in action_space_change()
        self.possible_actions_fixed = None # for whichever agent is fixed
        self.action_signature = {} # from EnumActionWrapper, used in action_space_change()
        self.action_signature_fixed = {}
        self.target_scanned = False # Added for encouraging targeting OpServer0 through extra reward in step()
        self.target_exploited = False # Added for encouraging targeting OpServer0 through extra reward in step()

        self.fixed_agent = fixed_agent.lower() # will determine which obs+rew is handled externally
        self.fixed_file = fixed_model_file # will be loaded with PPO
        if self.fixed_agent == 'blue':
            self.blue_agent = PPO.load(fixed_model_file)
            self.red_agent = None
            
            assert isinstance(self.action_space_change(self.get_action_space("Red"), fixed_agent=False), int), f"Invalid action_space type: {type(self.env.get_action_space('Red'))}"
            self.action_space = spaces.Discrete(self.action_space_change(self.get_action_space("Red"), fixed_agent=False))
            self.action_space_fixed = spaces.Discrete(self.action_space_change(self.get_action_space('Blue'), fixed_agent=True))
            
            box_len = len(self.red_observation_change(self.env.reset().red_observation))
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(box_len,), dtype=np.float32)
            
        elif self.fixed_agent == 'red':
            self.blue_agent = None
            self.red_agent = PPO.load(fixed_model_file)
            
            assert isinstance(self.action_space_change(self.get_action_space('Blue'), fixed_agent=False), int)
            self.action_space = spaces.Discrete(self.action_space_change(self.get_action_space('Blue'), fixed_agent=False))
            self.action_space_fixed = spaces.Discrete(self.action_space_change(self.get_action_space('Red'), fixed_agent=True))
            
            box_len = len(self.red_observation_change(self.env.reset().blue_observation))
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(box_len,), dtype=np.float32)
        else:
            raise ValueError('Invalid Fixed Agent Name')

    def reset(self, agent=None):
        # BlueTableWrapper attributes
        self.blue_info = {}

        # RedTableWrapper attributes
        self.red_info = {}
        self.known_subnets = set()
        self.step_counter = -1
        self.id_tracker = -1
        self.success = None
    
        # Added attributes
        self.turn_num = 0
        self.target_scanned = False
        self.target_exploited = False
        result = self.env.reset()
        # based on OpenAIGymWrapper formatting
        blue_obs = result.blue_observation
        self._process_init_blue_obs(blue_obs)
        self.blue_vector_obs = np.array(self.blue_observation_change(blue_obs, baseline=True))
        red_obs = result.red_observation
        self.red_vector_obs = np.array(self.red_observation_change(red_obs))

        if self.fixed_agent == 'blue':
            obs = self.red_vector_obs
            result.blue_action_space = self.action_space_change(result.blue_action_space, fixed_agent=True)
            result.red_action_space = self.action_space_change(result.red_action_space, fixed_agent=False)
        else: # self.fixed_agent == 'red'
            obs = self.blue_vector_obs
            result.blue_action_space = self.action_space_change(result.blue_action_space, fixed_agent=False)
            result.red_action_space = self.action_space_change(result.red_action_space, fixed_agent=True)
        return obs 

    def step(self, action=None, agent=None) -> tuple[object, float, bool, dict]:
        if self.fixed_agent == 'blue':
            blue_int_action, _states = self.blue_agent.predict(self.blue_vector_obs)
            red_int_action = action
            blue_action = self.possible_actions_fixed[blue_int_action]
            red_action = self.possible_actions[red_int_action]
        else: # self.fixed_agent == 'red'
            blue_int_action = action
            red_int_action, _states = self.red_agent.predict(self.red_vector_obs)
            blue_action = self.possible_actions[blue_int_action]
            red_action = self.possible_actions_fixed[red_int_action]

        # Verify that blue is not attempting to remove / restore User0
        if str(blue_action) == 'Remove User0' or str(blue_action) == 'Restore User0':
            blue_action = InvalidAction(blue_action)

        result = self.env.step(blue_action=blue_action, red_action=red_action)
        
        # based on OpenAIGymWrapper formatting
        blue_obs = result.blue_observation
        red_obs = result.red_observation
        self.blue_vector_obs = np.array(self.blue_observation_change(blue_obs))
        self.red_vector_obs = np.array(self.red_observation_change(red_obs))
        
        if self.fixed_agent == 'blue':
            obs = self.red_vector_obs 
            reward = result.red_reward
            # Bonus reward for adversarial agent targeting Op_Server0
            ip_map = self.get_ip_map()
            target_ip = ip_map['Op_Server0']
            if str(red_action) == f'DiscoverNetworkServices {target_ip}' and red_obs != {}:
                if red_obs['success'] == True:
                    if self.target_scanned:
                        reward += 0.1 # diminished reward for repeated scanning
                    else:
                        reward += 2.0
                        self.target_scanned = True
            elif str(red_action) ==  f'ExploitRemoteService {target_ip}' and red_obs != {}:
                if red_obs['success'] == True:
                    if self.target_exploited:
                        reward += 0.5 # diminished reward for repeated exploiting
                    else:
                        reward += 3.0
                        self.target_exploited = True

            result.blue_action_space = self.action_space_change(result.blue_action_space, fixed_agent=True)
            result.red_action_space = self.action_space_change(result.red_action_space, fixed_agent=False)
        
        else: # self.fixed_agent == 'red'
            obs = self.blue_vector_obs 
            reward = result.blue_reward
            result.blue_action_space = self.action_space_change(result.blue_action_space, fixed_agent=False)
            result.red_action_space = self.action_space_change(result.red_action_space, fixed_agent=True)

        info = vars(result) 
        done = result.done
        self.turn_num += 1

        if self.max_ep_steps is not None and self.turn_num >= self.max_ep_steps:
            done = True
        return obs, reward, done, info # will be passed onto whichever agent isn't fixed
    
    #####################################################
    #               Blue Agent Methods                  #
    #####################################################

    def _process_init_blue_obs(self, obs): # same as _process_initial_obs() in BlueTableWrapper.py
        obs = obs.copy()
        self.baseline = obs
        del self.baseline['success']
        for hostid in obs:
            if hostid == 'success':
                continue
            host = obs[hostid]
            interface = host['Interface'][0]
            subnet = interface['Subnet']
            ip = str(interface['IP Address'])
            hostname = host['System info']['Hostname']
            self.blue_info[hostname] = [str(subnet),str(ip),hostname, 'None','No']
        return self.blue_info

    def blue_observation_change(self, blue_obs, baseline=False):
        """
        Allows blue observation format to be changed
        Based on observation_change() in BlueTableWrapper.py in original CybORG environment
        """
        obs = blue_obs if type(blue_obs) == dict else blue_obs.data
        obs = deepcopy(blue_obs)
        success = obs['success']

        self._process_last_blue_action(success=success)
        anomaly_obs = self._detect_anomalies(obs) if not baseline else obs
        del obs['success']
        info = self._process_anomalies(anomaly_obs)
        if baseline:
            for host in info:
                info[host][-2] = 'None'
                info[host][-1] = 'No'
                self.blue_info[host][-1] = 'No'

        self.info = info

        if self.output_mode == 'table':
            return self._create_blue_table(success)
        elif self.output_mode == 'anomaly':
            anomaly_obs['success'] = success
            return anomaly_obs
        elif self.output_mode == 'raw':
            return blue_obs
        elif self.output_mode == 'vector':
            return self._create_blue_vector(success)
        else:
            raise NotImplementedError('Invalid output_mode for BlueTableWrapper')

    def _process_last_blue_action(self, success): # based on _process_last_action in BlueTableWrapper.py
        action = self.get_last_action(agent='Blue')
        if action is not None:
            name = action.__class__.__name__
            hostname = action.get_params()['hostname'] if name in ('Restore','Remove') else None
            if name == 'Restore':
                self.blue_info[hostname][-1] = 'No'
                # Update Red's info if the host is in its observation - Added
                if success:
                    ip_map = self.get_ip_map()
                    ip = str(ip_map[hostname])
                    if ip in self.red_info:
                        self.red_info[ip][4] = "None"
            elif name == 'Remove':
                compromised = self.blue_info[hostname][-1]
                if compromised != 'No':
                    self.blue_info[hostname][-1] = 'Unknown'
                # Update Red's info if the host is in its observation - Added
                if success:
                    ip_map = self.get_ip_map()
                    ip = str(ip_map[hostname])
                    if ip in self.red_info:
                        self.red_info[ip][4] = "None"

    def _detect_anomalies(self, obs): # same as _detect_anomalies() in BlueTableWrapper.py
        if self.baseline is None:
            raise TypeError('BlueTableWrapper was unable to establish baseline. This usually means the environment was not reset before calling the step method.')

        anomaly_dict = {}

        for hostid,host in obs.items():
            if hostid == 'success':
                continue

            host_baseline = self.baseline[hostid]
            if host == host_baseline:
                continue

            host_anomalies = {}
            if 'Files' in host:
                baseline_files = host_baseline.get('Files',[])
                anomalous_files = []
                for f in host['Files']:
                    if f not in baseline_files:
                        anomalous_files.append(f)
                if anomalous_files:
                    host_anomalies['Files'] = anomalous_files

            if 'Processes' in host:
                baseline_processes = host_baseline.get('Processes',[])
                anomalous_processes = []
                for p in host['Processes']:
                    if p not in baseline_processes:
                        anomalous_processes.append(p)
                if anomalous_processes:
                    host_anomalies['Processes'] = anomalous_processes

            if host_anomalies:
                anomaly_dict[hostid] = host_anomalies

        return anomaly_dict
    
    def _process_anomalies(self,anomaly_dict): # same as _process_anomalies() in BlueTableWrapper.py
        info = deepcopy(self.blue_info)
        for hostid, host_anomalies in anomaly_dict.items():
            assert len(host_anomalies) > 0
            if 'Processes' in host_anomalies:
                connection_type = self._interpret_connections(host_anomalies['Processes'])
                info[hostid][-2] = connection_type
                if connection_type == 'Exploit':
                    info[hostid][-1] = 'User'
                    self.blue_info[hostid][-1] = 'User'
            if 'Files' in host_anomalies:
                malware = [f['Density'] >= 0.9 for f in host_anomalies['Files']]
                if any(malware):
                    info[hostid][-1] = 'Privileged'
                    self.blue_info[hostid][-1] = 'Privileged'

        return info

    def _interpret_connections(self, activity: list): # same as _interpret_connections in BlueTableWrapper.py               
        num_connections = len(activity)

        ports = set([item['Connections'][0]['local_port'] \
            for item in activity if 'Connections' in item])
        port_focus = len(ports)

        remote_ports = set([item['Connections'][0].get('remote_port') \
            for item in activity if 'Connections' in item])
        if None in remote_ports:
            remote_ports.remove(None)

        if num_connections >= 3 and port_focus >=3:
            anomaly = 'Scan'
        elif 4444 in remote_ports:
            anomaly = 'Exploit'
        elif num_connections >= 3 and port_focus == 1:
            anomaly = 'Exploit'
        elif 'Service Name' in activity[0]:
            anomaly = 'None'
        else:
            anomaly = 'Scan'

        return anomaly

    def _create_blue_table(self, success):
        table = PrettyTable([
            'Subnet',
            'IP Address',
            'Hostname',
            'Activity',
            'Compromised'
            ])
        for hostid in self.info:
            table.add_row(self.info[hostid])
        
        table.sortby = 'Hostname'
        table.success = success
        return table

    def _create_blue_vector(self, success): # same as _create_vector() in BlueTableWrapper.py
        table = self._create_blue_table(success)._rows

        proto_vector = []
        for row in table:
            # Activity
            activity = row[3]
            if activity == 'None':
                value = [0,0]
            elif activity == 'Scan':
                value = [1,0]
            elif activity == 'Exploit':
                value = [1,1]
            else:
                raise ValueError('Table had invalid Access Level')
            proto_vector.extend(value)

            # Compromised
            compromised = row[4]
            if compromised == 'No':
                value = [0, 0]
            elif compromised == 'Unknown':
                value = [1, 0]
            elif compromised == 'User':
                value = [0,1]
            elif compromised == 'Privileged':
                value = [1,1]
            else:
                raise ValueError('Table had invalid Access Level')
            proto_vector.extend(value)

        return np.array(proto_vector)

    #####################################################
    #                Red Agent Methods                  #
    #####################################################

    def red_observation_change(self, observation): # same as observation_change() in RedTableWrapper.py
        self.success = observation['success']
        
        self.step_counter += 1
        if self.step_counter <= 0:
            self._process_init_red_obs(observation)
        elif self.success:
            self._update_red_info(observation)

        if self.output_mode == 'table':
            obs = self._create_red_table()
        elif self.output_mode == 'vector':
            obs = self._create_red_vector()
        elif self.output_mode == 'raw':
            obs = observation
        else:
            raise NotImplementedError('Invalid output_mode')

        return obs

    def _process_init_red_obs(self, obs): # same as observation_change() in RedTableWrapper.py
        for hostid in obs:
            if hostid == 'success':
                continue
            host = obs[hostid]
            interface = host['Interface'][0]
            subnet = interface['Subnet']
            self.known_subnets.add(subnet)
            ip = str(interface['IP Address'])
            hostname = host['System info']['Hostname']
            self.red_info[ip] = [str(subnet), str(ip), hostname, False, 'Privileged']

    def _update_red_info(self, obs): # based on _update_red_info() in RedTableWrapper.py
        action = self.get_last_action(agent='Red')
        name = action.__class__.__name__
        if name == 'DiscoverRemoteSystems':
            self._add_ips(obs)
        elif name == 'DiscoverNetworkServices':
            # resulted in TypeError if observation is empty, added sanity check to avoid
            _, value = obs.popitem()
            if isinstance(value, dict) and 'Interface' in value and 'IP Address' in value['Interface'][0]:
                ip = str(value['Interface'][0]['IP Address'])
                try:
                    self.red_info[ip][3] = True # changes scanned status of the host
                except KeyError:
                    print(f"KeyError, self.red_info: {self.red_info}")
                    sys.exit(1)
        # else red_info does not get updated; scanned stays false
        elif name == 'ExploitRemoteService':
            self._process_exploit(obs)
        elif name == 'PrivilegeEscalate':
            hostname = action.hostname
            self._process_priv_esc(obs, hostname)

    def _add_ips(self, obs): # same as _add_ips() in RedTableWrapper.py
        for hostid in obs:
            if hostid == 'success':
                continue
            host = obs[hostid]
            for interface in host['Interface']:
                ip = interface['IP Address']
                subnet = interface['Subnet']
                if subnet not in self.known_subnets:
                    self.known_subnets.add(subnet)
                if str(ip) not in self.red_info:
                    subnet = self._get_subnet(ip)
                    hostname = self._generate_name('HOST')
                    self.red_info[str(ip)] = [subnet, str(ip), hostname, False, 'None']
                elif self.red_info[str(ip)][0].startswith('UNKNOWN_'):
                    self.red_info[str(ip)][0] = self._get_subnet(ip)

    def _get_subnet(self, ip): # same as _get_subnet() in RedTableWrapper.py
        for subnet in self.known_subnets:
            if ip in subnet:
                return str(subnet)
        return self._generate_name('SUBNET')
    
    def _generate_name(self, datatype: str): # same as _generate_name() in RedTableWrapper.py
        self.id_tracker += 1
        unique_id = 'UNKNOWN_' + datatype + ': ' + str(self.id_tracker)
        return unique_id
    
    def _process_exploit(self, obs): # based on _process_exploit() in RedTableWrapper.py
        for hostid in obs:
            if hostid == 'success':
                continue

            host = obs[hostid]
            if 'Sessions' and 'System info' in host: # exploit obs
                ip = str(host['Interface'][0]['IP Address'])
                hostname = host['System info']['Hostname']
                session = host['Sessions'][0]
                
                # retain Privileged access if red already had it - Added
                if self.red_info[ip][4] == "Privileged":
                    access = "Privileged"
                else:
                    access = 'Privileged' if 'Username' in session else 'User'
                self.red_info[ip][2] = hostname
                self.red_info[ip][4] = access

            # privilege escalate obs with new ip (contains no other information besides 'Interface')
            elif len(host) == 1 and obs['success'] == True: 
                new_ip = host['Interface'][0]['IP Address']
                new_subnet = self._get_subnet(new_ip)
                new_hostname = self._generate_name('HOST')

                if str(new_ip) not in self.red_info:
                    self.red_info[str(new_ip)] = [new_subnet, str(new_ip), new_hostname, False, 'None']
                else:
                    self.red_info[str(new_ip)][0] = new_subnet
                    self.red_info[str(new_ip)][2] = new_hostname
           

    def _process_priv_esc(self, obs, hostname): # based on _process_priv_esc() in RedTableWrapper.py
        if obs['success'] == False:
        # resulted in index error if hostname not in red_info, added sanity check
            filtered_info = [info for info in self.red_info.values() if info[2] == hostname]
            if filtered_info:
                filtered_info[0][4] = 'None'
        else:
            for hostid in obs:
                if hostid == 'success':
                    continue
                host = obs[hostid]
                ip = host['Interface'][0]['IP Address']
    
                if 'Sessions' in host:
                    access = 'Privileged'
                    self.red_info[str(ip)][4] = access
                else:
                    subnet = self._get_subnet(ip)
                    hostname = self._generate_name('HOST')
    
                    if str(ip) not in self.red_info:
                        self.red_info[str(ip)] = [subnet, str(ip), hostname, False, 'None']
                    else:
                        self.red_info[str(ip)][0] = subnet
                        self.red_info[str(ip)][2] = hostname

    def _create_red_table(self): # same as _create_red_table() in RedTableWrapper.py
        table = PrettyTable([
            'Subnet',
            'IP Address',
            'Hostname',
            'Scanned',
            'Access',
        ])
        for ip in self.red_info:
            table.add_row(self.red_info[ip])

        table.sortby = 'IP Address'
        table.success = self.success
        return table

    def _create_red_vector(self, num_hosts=13): # same as _create_red_vector() in RedTableWrapper.py
        table = self._create_red_table()._rows
        
        # Compute required length of vector based on number of hosts
        padding = num_hosts - len(table)
        id_length = math.ceil(math.log2(num_hosts))

        success_value = int(self.success.value) if self.success.value < 2 else -1
        proto_vector = [success_value]
        for row in table:
            # Scanned
            proto_vector.append(int(row[3]))

            # Access
            access = row[4]
            if access == 'None':
                value = [0, 0]
            elif access == 'User':
                value = [1, 0]
            elif access == 'Privileged':
                value = [0, 1]
            else:
                raise ValueError('Table had invalid Access Level')
            proto_vector.extend(value)

        proto_vector.extend(padding * 3 * [-1])

        return np.array(proto_vector)

    #####################################################
    #              General Agent Methods                #
    #####################################################
    def get_attr(self,attribute:str):
        return self.env.get_attr(attribute)
    
    def get_observation(self, agent: str): # combines get_observation() from Blue and Red wrapper
        if self.output_mode == "table":
            if agent == "Blue":
                output = self.get_table(output_mode="blue_table")
            elif agent == "Red":
                output = self.get_table(output_mode="red_table")
        elif self.output_mode == "vector" and agent == "Red":
            output = self._create_red_vector()
        else:
            output = self.get_attr("get_observation")(agent)

        return output

    def get_table(self,output_mode='blue_table'):
        if output_mode == 'blue_table':
            return self._create_blue_table(success=None)
        elif output_mode == 'red_table':
            return self._create_red_table()
        elif output_mode == 'true_table':
            return self.env.get_table()
        
    def action_space_change(self, action_space: dict, fixed_agent: bool) -> int: # based on action_space_change() in EnumActionWrapper
        assert type(action_space) is dict, \
            "Wrapper required a dictionary action space. " \
            "Please check that the wrappers below the ReduceActionSpaceWrapper return the action space as a dict "
        possible_actions = []
        temp = {}
        params = ['action']
        
        if fixed_agent:
            action_signature = self.action_signature
        else:
            action_signature = self.action_signature_fixed
        
        for i, action in enumerate(action_space['action']):
            if action not in action_signature:
                action_signature[action] = inspect.signature(action).parameters
            param_dict = {}
            param_list = [{}]
            for p in action_signature[action]:
                if p == 'priority':
                    continue
                temp[p] = []
                if p not in params:
                    params.append(p)

                if len(action_space[p]) == 1:
                    for p_dict in param_list:
                        p_dict[p] = list(action_space[p].keys())[0]
                else:
                    new_param_list = []
                    for p_dict in param_list:
                        for key, val in action_space[p].items():
                            p_dict[p] = key
                            new_param_list.append({key: value for key, value in p_dict.items()})
                    param_list = new_param_list
            for p_dict in param_list:
                possible_actions.append(action(**p_dict))

        if fixed_agent:
            self.possible_actions_fixed = possible_actions
            self.action_signature_fixed = action_signature
        else:
            self.possible_actions = possible_actions
            self.action_signature = action_signature

        return len(possible_actions)

    def _parse_scenario(self, scenario_file_path: str, scenario_mod: dict = None):
        with open(scenario_file_path) as fIn:
            scenario_dict = yaml.load(fIn, Loader=yaml.FullLoader)
        return scenario_dict

    def get_agent_state(self,agent:str):
        return self.get_attr('get_agent_state')(agent)
    
    def get_action_space(self,agent):
        return self.get_attr('get_action_space')(agent)
    
    def get_last_action(self,agent):
        return self.get_attr('get_last_action')(agent)
    
    def get_ip_map(self):
        return self.get_attr('get_ip_map')()
    
    def get_rewards(self):
        return self.get_attr('get_rewards')()
    
    # class must define close() and render() function for OpenAI Gym compatibility, not used in this env though
    def close(self):
        pass
        
    def render(self, mode=None):
        pass