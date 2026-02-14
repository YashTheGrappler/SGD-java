package learning.AI;

import java.util.*;

class NeuronContext {
	private Neuron neuron;
	private List<Double> inputs;
	private Double innerResult;
	private Double activationResult;
	
	NeuronContext(Neuron neuron, List<Double> inputs, Double innerResult, Double activationResult){
		this.neuron = neuron;
		this.inputs = inputs;
		this.innerResult = innerResult;
		this.activationResult = activationResult;
	}
	
	NeuronContext(){}
	
	public Neuron getNeuron() {
		return this.neuron;
	}
	
	public List<Double> getWeights() {
		return this.neuron.getWeights();
	}
	
	public Double getWeight(int index) {
		return this.neuron.getWeights().get(index);
	}
	
	public List<Double> getInputs() {
		return this.inputs;
	}
	
	public Double getInput(int index) {
		return this.inputs.get(index);
	}
	
	public Double getInnerResult() {
		return this.innerResult;
	}
	
	public Double getActivationResult() {
		return this.activationResult;
	}
	
	public String toString() {
		return this.innerResult + ", " + this.activationResult;
	}
	
	public boolean equals(Object o) {
		return ((NeuronContext)o).getInnerResult() == this.getInnerResult() && ((NeuronContext)o).getActivationResult() == this.activationResult;
	}
	
	public int hashCode() {
		return Double.hashCode(this.innerResult) * 31 + Double.hashCode(this.activationResult);
	}
}