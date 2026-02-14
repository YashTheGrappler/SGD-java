package learning.AI;

import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.io.Serializable;
import java.util.*;
import java.util.function.UnaryOperator;

public class NeuralNetwork implements Serializable {
    private final List<List<Neuron>> layers;
    private final Activation activation;

    public NeuralNetwork(int numOfLayers, int neuronsInLayer, Activation activation){
        this.activation = activation;
        this.layers = new ArrayList<>(numOfLayers + 1);
        
        List<Neuron> layer = new ArrayList<>(neuronsInLayer);
        for (int l = 0; l < numOfLayers; l++) {
        	layer.clear();
            for (int n = 0; n < neuronsInLayer; n++) {
                layer.add(new Neuron(neuronsInLayer));
            }
            this.layers.add(layer);
        }
        layer = new ArrayList<>(1);
        layer.add(new Neuron(neuronsInLayer));
        layers.add(layer);
    }
	
    List<List<NeuronContext>> feedForwardWithContext(List<Double> inputs) {
    	List<List<NeuronContext>> context = new ArrayList<List<NeuronContext>>(this.layers.size()); 
		List<NeuronContext> temp = new ArrayList<NeuronContext>(inputs.size());
		UnaryOperator<Double> f = this.activation.getF();
	
		for(List<Neuron> layer : this.layers) {
			for(Neuron neuron : layer) {
				temp.add(neuron.getOutputWithContext(inputs, f));	
				}
				context.add(new ArrayList<NeuronContext>(temp));
				inputs = temp.stream().map(NeuronContext::getActivationResult).toList();
				temp.clear();
			}
		return context;
	}
	
	Double feedForward(List<Double> inputs) {
		List<Double> temp = new ArrayList<Double>(inputs.size());
		UnaryOperator<Double> f = this.activation.getF(); 
		for(List<Neuron> layer : this.layers) {
			for(Neuron neuron : layer) {
				temp.add(neuron.getOutput(inputs, f));	
			}
			inputs = new ArrayList<Double>(temp);
			temp.clear();
		}
		return inputs.get(0);
	}
	
	void serializeTo(String path) throws Exception{
		Controller.outputDirectoryCheck(path);
		try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(path))) {
			oos.writeObject(this);
			System.out.println("Save success");
		} catch (Exception e) {
			System.out.println("Save error");
			throw e;
		}
	}
	
	static NeuralNetwork deserializeFrom(String path) throws Exception{
		try(ObjectInputStream oin = new ObjectInputStream(new FileInputStream(path))) {
			NeuralNetwork model = (NeuralNetwork)oin.readObject();
			System.out.println("Load success");
			return model;
		}catch(Exception e) {
			System.out.println("Load error");
			throw e;
		}
	}
	
	public List<List<Neuron>> getLayers() {
		return this.layers;
	}
	
	public Activation getActivation() {
		return this.activation;
	}
}