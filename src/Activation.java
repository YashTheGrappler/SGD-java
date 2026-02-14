package learning.AI;

import java.util.function.*;

class Activation {
	private UnaryOperator<Double> f;
	private UnaryOperator<Double> df;
	
	Activation(UnaryOperator<Double> f, UnaryOperator<Double> df) {
		this.f = f;
		this.df = df;
	}
	
	public UnaryOperator<Double> getF() {
		return this.f;
	}
	
	public UnaryOperator<Double> getdF() {
		return this.df;
	}
}