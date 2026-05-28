import time
import math
import numpy as np
from matplotlib import pyplot as plt


class GlobalClock:

    def __init__(self, dtps_cap=None):
        self.timestep = 1
        self.start_time = None
        self.current_time = 0
        self.running = False
        self.dtps_cap = dtps_cap  # Timesteps per second. 1000 for Reality Coherence (assuming no CPU throttling).

    def start(self):

        self.start_time = time.perf_counter()
        self.running = True

        while self.running:

            if self.dtps_cap is not None:
                target = self.start_time + (self.current_time / self.dtps_cap)
                now = time.perf_counter()
                sleep_time = target - now

                if sleep_time > 0:
                    time.sleep(sleep_time)

            self.current_time += self.timestep  # Advance time by one step

            yield self.current_time

    def stop(self):
        self.running = False


class LIFNeuron:

    def __init__(self, membrane_tau=20, threshold_tau=20,
                 threshold_rest=1, threshold_jump_factor=0.1, reset_current=0, hard_refractory_value=2):

        # Decay factors

        self.membrane_tau = membrane_tau
        self.threshold_tau = threshold_tau

        # Membrane fixed variables.

        self.membrane_decay = math.exp(-1 / self.membrane_tau)  # Leak
        self.alpha_b_current = 1 - self.membrane_decay

        # Threshold dynamics

        self.threshold_rest = threshold_rest  # Baseline threshold
        self.threshold = self.threshold_rest  # Initial threshold
        self.threshold_decay = math.exp(-1 / self.threshold_tau)
        self.threshold_jump_factor = threshold_jump_factor
        self.threshold_jump = self.threshold_rest * self.threshold_jump_factor

        self.reset_current = reset_current
        self.current = 0  # Membrane current
        self.hard_refractory_counter = 0  # It will be 2ms (simulated, UNIVERSAL hard-coded)
        self.hard_refractory_value = hard_refractory_value

    def step(self, y):

        self.current = self.current * self.membrane_decay + y * self.alpha_b_current

        self.threshold = self.threshold_rest + (self.threshold - self.threshold_rest) * self.threshold_decay

        if self.hard_refractory_counter != 0:
            self.hard_refractory_counter -= 1
        else:
            if self.current >= self.threshold:
                return self.fire()

        return 0

    def fire(self):

        self.current = self.reset_current  # ONLY the membrane current
        self.hard_refractory_counter = self.hard_refractory_value  # ms refractory period
        self.threshold += self.threshold_jump

        return 1


class Synapse:

    def __init__(self, fast_tau=2, slow_tau=10, weight=1, synaptic_delay=0):

        self.weight = weight

        # Buffer (synaptic delay)

        self.synaptic_delay = synaptic_delay
        self.buffer_size = self.synaptic_delay + 1
        self.buffer = [0] * self.buffer_size
        self.buffer_index = 0

        # Decay factors

        self.fast_tau = fast_tau
        self.slow_tau = slow_tau

        # Alpha fixed variables.

        self.fast_decay = math.exp(-1 / self.fast_tau)
        self.slow_decay = math.exp(-1 / self.slow_tau)  # Synaptic decay
        self.alpha_b_y = 1 - self.slow_decay

        self.x = 0.0  # Local synaptic activation (tracks recent impulses)
        self.y = 0.0  # PSP

    def step(self, input_spike):

        self.x *= self.fast_decay

        self.x += input_spike * self.weight  # Since the spikes are discrete (binary), the input is the weight.

        self.y = self.y * self.slow_decay + self.x * self.alpha_b_y

        self.buffer[(self.buffer_index + self.synaptic_delay) % self.buffer_size] += self.y

        output = self.buffer[self.buffer_index]
        self.buffer[self.buffer_index] = 0

        self.buffer_index = (self.buffer_index + 1) % self.buffer_size

        return output  # We return the PSP to the neuron for integration.


class Network:

    def __init__(self):

        self.layers_list = []

        self.connections = []

        self.neurons = {}
        self.neuron_states = {}
        self.pre_neurons_id = []
        self.last_neurons_id = set()

        self.input_channels = []
        self.input_channel_indices = {}
        self.input_checks = False

        self.network_outputs = {}

    def add_input_channel(self):

        input_channel_id = f"I{len(self.input_channels)}"

        self.input_channels.append(input_channel_id)

        self.input_channel_indices[input_channel_id] = len(self.input_channels) - 1

        return input_channel_id

    def add_neuron(self, neuron):

        neuron_id = len(self.neurons)

        self.neurons[neuron_id] = neuron

        self.neuron_states[neuron_id] = 0

        return neuron_id

    def connect(self, pre_neuron_id, synapse, post_neuron_id):

        self.connections.append([pre_neuron_id, synapse, post_neuron_id])
        self.pre_neurons_id.append(pre_neuron_id)

        #  Initialize output neurons

        self.last_neurons_id = set()

        for pre_id, synapse, post_id in self.connections:
            if post_id not in self.pre_neurons_id:
                self.last_neurons_id.add(post_id)  # Find last neurons

    def get_currents(self):
        return [neuron.current for neuron in self.neurons.values()]

    def get_thresholds(self):
        return [neuron.threshold for neuron in self.neurons.values()]

    def compute_synaptic_currents(self, binary_input):

        #  Initialize accumulated neuron inputs

        post_neuron_accumulated_inputs = {neuron_id: 0.0 for neuron_id in self.neurons}

        #  Compute all synaptic currents

        for pre_id, synapse, post_id in self.connections:

            if pre_id in self.input_channels:
                pre_input = binary_input[self.input_channel_indices[pre_id]]  # Neuron is input layer.
            else:
                pre_input = self.neuron_states[pre_id]

            post_neuron_accumulated_inputs[post_id] += synapse.step(pre_input)  # Accumulate neuron-specific inputs.

        return post_neuron_accumulated_inputs

    def update_all_neurons(self, post_neuron_accumulated_inputs):

        neuron_binary_outputs = {}

        #  Update all neurons simultaneously

        for neuron_id, neuron in self.neurons.items():

            neuron_output = neuron.step(post_neuron_accumulated_inputs[neuron_id])
            neuron_binary_outputs[neuron_id] = neuron_output

            if neuron_id in self.last_neurons_id:
                self.network_outputs[neuron_id] = neuron_output

        return neuron_binary_outputs

    def step(self, binary_input):

        if not self.input_checks:
            self.input_type_dimension_check(binary_input)

        self.network_outputs = {}

        post_neuron_accumulated_inputs = self.compute_synaptic_currents(binary_input)

        neuron_binary_outputs = self.update_all_neurons(post_neuron_accumulated_inputs)

        self.neuron_states = neuron_binary_outputs  # Set new network state.

        return self.network_outputs  # The output of the step is the output of the network at that timestep.

    def input_type_dimension_check(self, binary_input):

        if not isinstance(binary_input, (list, tuple)):
            raise TypeError(
                "Network input must be a list or tuple."
            )

        if len(binary_input) != len(self.input_channels):
            raise ValueError(
                f"Expected {len(self.input_channels)} input channels, "
                f"but received {len(binary_input)}."
            )

        self.input_checks = True

    def fc_populate(self, layers_list):
        self.layers_list = layers_list


def value_visualization(values):

    indices = np.arange(len(values))

    plt.figure()
    plt.plot(indices, values, marker='o', linestyle='-')
    plt.xlabel("Timestep")
    plt.ylabel("Value")
    plt.title("Visualization")
    plt.grid(True)
    plt.show()


# Example usage
if __name__ == "__main__":

    clock = GlobalClock()  # The way the clock and decays are designed, the arbitrary simulated time unit is ms.

    # Sample Spike train
    spike_times = [20, 21, 22, 23, 24, 30, 50]
    T = 100  # Assume T timesteps for testing.
    spikes = [0] * T
    spikes2 = [0] * T
    for ts in spike_times:
        spikes[ts] = 1
        spikes2[ts] = 1

    current_values = []
    threshold_values = []

    '''
    
    synapse1 = Synapse(weight=10)
    neuron1 = LIFNeuron()
    synapse2 = Synapse(weight=10)
    neuron2 = LIFNeuron()
    synapse3 = Synapse(weight=10)
    neuron3 = LIFNeuron()

    current_values_1 = []
    current_values_2 = []
    current_values_3 = []
    
    '''

    network = Network()

    neuron1_id = network.add_neuron(LIFNeuron())
    neuron2_id = network.add_neuron(LIFNeuron())
    neuron3_id = network.add_neuron(LIFNeuron())

    input1_channel = network.add_input_channel()
    input2_channel = network.add_input_channel()

    #  Deliberate spaghetti

    network.connect(neuron1_id, Synapse(weight=10), neuron3_id)
    network.connect(neuron2_id, Synapse(weight=10, synaptic_delay=10), neuron3_id)
    network.connect(input1_channel, Synapse(weight=10), neuron1_id)
    network.connect(input2_channel, Synapse(weight=10, synaptic_delay=10), neuron2_id)

    for t in clock.start():
        try:

            output = network.step([spikes[t], spikes2[t]])

            # The network must receive the input each timestep. Input should be a list.

            current_values.append(network.get_currents())
            #threshold_values.append(network.get_thresholds())

            if list(output.values()).__contains__(1):
                print(output)
                #print(output.values())
                #print(list(output.values()))
                print(t)
                #print()


            '''
            
            output = neuron3.step(synapse3.step(neuron2.step(synapse2.step(neuron1.step(synapse1.step(spikes[t]))))))

            current_values_1.append(neuron1.current)
            current_values_2.append(neuron2.current)
            current_values_3.append(neuron3.current)

            if output:
                print(t)
            
            '''

        except Exception as e:
            print(e)
            for i, neuron in network.neurons.items():
                print(neuron)
                neuron_i_currents = [step[i] for step in current_values]
                #neuron_i_thresholds = [step[i] for step in threshold_values]
                value_visualization(neuron_i_currents)
                #value_visualization(neuron_i_thresholds)
                
            '''
            value_visualization(current_values_1)
            value_visualization(current_values_2)
            value_visualization(current_values_3)
            '''

            clock.stop()


