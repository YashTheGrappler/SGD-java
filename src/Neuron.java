package learning.AI;

import java.io.*;
import java.util.*;
import java.util.function.UnaryOperator;

public class Neuron implements Serializable {
	private List<Double> weights;
	private double bias;
	
	Neuron(List<Double> weights, double bias) {
		this.weights = weights;
		this.bias = bias;
	}
	
	Neuron(int numOfWeights) {
		this.weights = new ArrayList<>(numOfWeights);
		Random random = new Random();
		for(int weight = 0; weight < numOfWeights; weight++) {
			this.weights.add(random.nextDouble(-0.5, 0.5));//random!
		}
	}
	
	Neuron() {}
	
	public NeuronContext getOutputWithContext(List<Double> inputs, UnaryOperator<Double> activation) {
		int weightsLength = this.weights.size();
		try {
		if(inputs.size() != weightsLength) {
			System.out.println(inputs.size());
			throw new IOException("Number of inputs must be " + weightsLength);
		}
		}catch(IOException e){
			e.printStackTrace();
		}
		double innerResult = this.innerFunction(inputs, activation);
		return new NeuronContext(this, inputs, innerResult, activation.apply(innerResult));
	}
	
	public Double getOutput(List<Double> inputs, UnaryOperator<Double> activation) {
		int weightsLength = this.weights.size();
		try {
		if(inputs.size() != weightsLength) {
			System.out.println(inputs.size());
			throw new IOException("Number of inputs must be " + weightsLength);
		}
		}catch(IOException e){
			e.printStackTrace();
		}
		return activation.apply(this.innerFunction(inputs, activation));
	}
	
	private Double innerFunction(List<Double> inputs, UnaryOperator<Double> activation) {
		Double sum = 0.0;
		Iterator<Double> InIterator = inputs.iterator();
		for(Double weight : this.weights) {
			sum += InIterator.next() * weight;
		}
		return sum + this.bias;
	}
	
	public List<Double> getWeights() {
		return this.weights;
	}
	
	public double getBias() {
		return this.bias;
	}
	
	public void setWeights(List<Double> weights) {
		this.weights = weights;
	}
	
	public void setBias(double bias) {
		this.bias = bias;
	}
	
	public String toString() {
		String string = "";
		for(int i = 0; i < this.weights.size(); i++) {
			string += this.weights.get(i) + " * x" + (i + 1) + " + ";
		}
		string += this.bias;
		return string;
	}
	
	public boolean equals(Object o) {
		return this.weights == ((Neuron)o).weights && this.bias == ((Neuron)o).bias;
	}
	
	public int hashCode() {
		return this.weights.hashCode() * 31 + Double.hashCode(this.bias);
	}
}