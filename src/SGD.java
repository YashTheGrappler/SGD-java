package learning.AI;

import java.util.Iterator;
import java.util.*;
import java.util.function.*;

class SGD implements Optimizer {
	private final Double lr;
	
	SGD (double lr) {
		this.lr = lr;
	}
	@Override
	public void step(NeuralNetwork net, List<Double> inputs, Double trueAnswer) {
		List<List<NeuronContext>> context = net.feedForwardWithContext(inputs);
		Map<NeuronContext, Double> dfs = this.toDfsMap(context, 
												       getdfsLayers(context,
															        net.getActivation(),
													   		        trueAnswer));
		this.changeWeights(dfs);
	}
	
	@Override
	public Double loss(NeuralNetwork net, List<Double> inputs, Double trueAnswer) {
	    double error = trueAnswer - net.feedForward(inputs);
	    return error * error;
    }
	
	private void changeWeights(Map<NeuronContext, Double> dfs) {
		dfs.forEach((context, df) -> { List<Double> weights = context.getWeights();
									for(int i = 0; i < weights.size(); i++) {
										weights.set(i, weights.get(i) - (lr * df * context.getInput(i)));
									}});
	}
	
	private Map<NeuronContext, Double> toDfsMap(List<List<NeuronContext>> context, List<List<Double>> dfsLayers) {
	    HashMap<NeuronContext, Double> map = new HashMap<>();

	    for (int l = 0; l < context.size(); l++) {
	        for (int i = 0; i < context.get(l).size(); i++) {
	            map.put(context.get(l).get(i), dfsLayers.get(l).get(i));
	        }
	    }
	    return map;
	}
	
	private List<List<Double>> getdfsLayers(List<List<NeuronContext>> context, Activation activation, Double trueAnswer){
		List<List<Double>> dfsLayers = new ArrayList<>(context.size());
		for (int i = 0; i < context.size(); i++) {
			dfsLayers.add(new ArrayList<>(context.get(i).size()));
		}
		dfsLayers.getLast().add(2 * (context.getLast().get(0).getActivationResult() - trueAnswer)
				* activation.getdF().apply(context.getLast().get(0).getInnerResult()));
		
		List<Double> temp;
		Double sum;
		for (int layerIndex = context.size() - 2; layerIndex > -1; layerIndex--) {
			temp = new ArrayList<>(context.get(layerIndex).size());
			for(int neuronIndex = 0; neuronIndex < context.get(layerIndex).size(); neuronIndex++) {
				sum = 0.0;
				for(int previousNeuronIndex = 0; previousNeuronIndex < dfsLayers.get(layerIndex + 1).size(); previousNeuronIndex++) {
					sum += dfsLayers.get(layerIndex + 1).get(previousNeuronIndex) 
							* context.get(layerIndex + 1).get(previousNeuronIndex).getWeight(neuronIndex)
							* activation.getdF().apply(context.get(layerIndex).get(neuronIndex).getInnerResult());
				}
				temp.add(sum);
			}
			dfsLayers.set(layerIndex, temp);
		}
		return dfsLayers;
	}
}