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

        #print(f"SPIKE, {self.current}, {self.threshold}")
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

        self.neurons = []
        self.synapses = []

        self.connections = []

        self.output = None

    def add_synapse(self):
        self.synapses.append(Synapse(weight=10))

    def add_neuron(self):
        self.neurons.append(LIFNeuron())

    def connect(self, pre_neuron, synapse, post_neuron):
        self.connections.append([pre_neuron, synapse, post_neuron])

    def step(self, binary_input):

        neuron_outputs = {}

        for connection in self.connections:

            if connection[0] is None:
                self.output = connection[2].step(connection[1].step(binary_input))

            else:
                self.output = connection[2].step(connection[1].step(neuron_outputs[connection[0]]))

            neuron_outputs[connection[2]] = self.output

        return self.output  # The output of the step is the output of the network.

    def fc_populate(self, layers_list):
        self.layers_list = layers_list


def value_visualization(current_values):

    indices = np.arange(len(current_values))

    plt.figure()
    plt.plot(indices, current_values, marker='o', linestyle='-')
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
    spikes = np.zeros(T)
    for ts in spike_times:
        spikes[ts] = 1

    current_values_1 = []
    current_values_2 = []
    threshold_values_1 = []
    threshold_values_2 = []

    synapse1 = Synapse(weight=10)
    neuron1 = LIFNeuron()
    synapse2 = Synapse(weight=10)
    neuron2 = LIFNeuron()

    network = Network()
    network.connect(None, synapse1, neuron1)
    network.connect(neuron1, synapse2, neuron2)

    current1 = 0
    current2 = 0

    for t in clock.start():
        try:
            output = network.step(spikes[t])

            current_values_1.append(neuron1.current)
            current_values_2.append(neuron2.current)

            if output:
                print(t)

              # The network must receive the input each timestep.
              # The network must receive the input each timestep.

            '''
            neuron2.step(synapse2.step(neuron1.step(synapse1.step(spikes[t]))))

            current_values_1.append(neuron1.current)
            threshold_values_1.append(neuron1.threshold)
            current_values_2.append(neuron2.current)
            threshold_values_2.append(neuron2.threshold)
            '''

        except:
            value_visualization(current_values_1)
            #value_visualization(threshold_values_1)
            value_visualization(current_values_2)
            #value_visualization(threshold_values_2)
            clock.stop()


