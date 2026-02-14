package learning.AI;

import java.util.*;

public class Dispatcher {
	public static void main(String[] args) {
		NeuralNetwork o6 = new NeuralNetwork(16, 16, new Activation(
				(input) -> 1.0/(1.0 + Math.exp(-1 * input)),
				(input) -> (1.0/(1.0 + Math.exp(-1 * input))) * (1 - 1.0/(1.0 + Math.exp(-1 * input)))));
		
		List<Double> inputs = new ArrayList<>(16);
		for(int i = 0; i < 16; i++) {
			inputs.add(1.0);
		}
		
		Optimizer sgd = new SGD(1);;
		for(int i = 0; i < 100; i++) {
			sgd.step(o6, inputs, 0.314159265359);
			System.out.print(sgd.loss(o6, inputs, 0.314159265359) + " ");
			System.out.println(o6.feedForward(inputs));//IT WORKSSS!!!!!!!!!!!
		}
	}
}