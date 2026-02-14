package learning.AI;

import java.util.*;

interface Optimizer {
    void step(NeuralNetwork net, List<Double> inputs, Double trueAnswer);
    
    Double loss(NeuralNetwork net, List<Double> inputs, Double trueAnswer);
}