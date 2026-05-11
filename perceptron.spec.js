const {assert} = require('chai');
const Logger = require('log-ng');
const path = require('node:path');
const {
	generate2x1Data,
	generate3x2Data,
} = require('./datagen.js');
const {
	DualArray,
	DualNumber
} = require('./Dual.js');
const { Perceptron, Layer } = require('./Perceptron.js');

const logger = new Logger(path.basename(__filename));

describe('Layer', function(){
	it('should initialize with correct weight and bias shapes', function(){
		const l = new Layer(3, 2);
		assert.equal(l.weights().length, 6);
		assert.equal(l.bias().length, 2);
	});

	it('should forward propagate correctly (W*X + B)', function(){
		const l = new Layer(2, 1);
		l.activation = Perceptron.IDENTITY;
		l.weights(0.5, 0.5);
		l.bias(0.1);

		const input = DualArray(2, 1, [1, 1]);
		const output = l.forward(input);

		assert.approximately(output[0][0].real, 1.1, 1e-10);
	});

	it('should update weights and biases based on gradients', function(){
		const l = new Layer(1, 1);
		l.activation = Perceptron.IDENTITY;
		l.weights(1.0);
		l.bias(0.0);

		const input = DualArray(1, 1, [1.0]);
		const output = l.forward(input);

		const diff = output[0][0].sub(2.0);
		const loss = diff.mul(diff).mul(0.5);
		loss.backprop();

		l.update(0.1);

		assert.approximately(l.weights()[0], 1.1, 1e-10);
		assert.approximately(l.bias()[0], 0.1, 1e-10);
	});
});

describe('Perceptron', function(){
	it('should initialize weights with no hidden layer', function(){
		const p = new Perceptron([2, 1]);
		assert.equal(p.weights().length, 3);
	});

	it('should initialize with correct total weight and bias count', function(){
		// [2 inputs, 3 hidden, 1 output]
		const p = new Perceptron([2, 3, 1]);
		// Layer 1: 2 inputs -> 3 outputs. Weights: 2*3=6, Biases: 3. Total: 9
		// Layer 2: 3 inputs -> 1 output.  Weights: 3*1=3, Biases: 1. Total: 4
		// Global Total: 13
		assert.equal(p.weights().length, 13);
	});

	it('should allow setting activation function', function(){
		const p = new Perceptron([2, 1]);

		// Option 1: Function operating on DualArray via element-wise map
		p.activation = x => x.map(val => val.mul(2));
		const yFunctional = p.forward(1, 1)[0][0];
		logger.debug(`Custom functional activation output: ${yFunctional}`);
		assert.ok(yFunctional instanceof DualNumber);

		// Option 2: Analytical activation object { f, df }
		p.activation = {
			f: x => x * 2,
			df: _x => 2
		};
		const yAnalytical = p.forward(1, 1)[0][0];
		logger.debug(`Custom analytical activation output: ${yAnalytical}`);
		assert.ok(yAnalytical instanceof DualNumber);
	});

	it('should update all layers when activation property is set', function(){
		const p = new Perceptron([2, 2, 1]);

		p.activation = Perceptron.RELU;

		// We can't easily check private layer activation property,
		// but we can check the getter which pulls from layers[0]
		assert.strictEqual(p.activation, Perceptron.RELU);

		p.activation = Perceptron.IDENTITY;
		assert.strictEqual(p.activation, Perceptron.IDENTITY);
	});

	it('should allow setting loss function', function(){
		const p = new Perceptron([2, 1]);
		p.loss = (yPred, yTarget) => {
			const diff = yPred.sub(DualNumber(yTarget, 0));
			return diff.mul(diff).mul(DualNumber(0.5, 0));
		};
		const y = p.forward(1, 1)[0][0];
		const loss = p.loss(y, 3);
		logger.debug(`Custom loss output: ${loss}`);
		assert.ok(loss instanceof DualNumber);
	});

	it('should allow switching between built-in loss functions', function(){
		const p = new Perceptron([2, 1]);
		p.activation = Perceptron.IDENTITY;
		p.forward(1, 1);

		p.loss = Perceptron.MAE;
		p.backward([2]);

		p.update(0.1);

		p.loss = Perceptron.HUBER;
		p.forward(1, 1);
		p.backward([2]);
		p.update(0.1);
	});

	it('should allow manually setting weights', function(){
		const p = new Perceptron([2, 1]);
		p.activation = Perceptron.RELU;

		p.weights(0.1, 0.2, 0.3);
		const y = p.forward(0, 0)[0][0];
		assert.strictEqual(y.real, 0.3);
	});

	it('should correctly calculate number of weights', function(){
		const numInputs = 3;
		const numOutputs = 2;

		const p = new Perceptron([numInputs, numOutputs]);
		assert.equal(p.weights().length, (numInputs + 1) * numOutputs);
	});

	it('should handle arbitrary number of inputs', function(){
		const numInputs = 5;
		const p = new Perceptron([numInputs, 1]);
		p.activation = Perceptron.RELU;

		const inputs = [1, 2, 3, 4, 5];
		const weights = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
		p.weights(...weights);

		const expectedOutput = inputs.reduce((sum, x, i) => sum + x * weights[i], weights[weights.length - 1]);

		const y = p.forward(...inputs)[0][0];
		logger.debug(`Output with ${numInputs} inputs: ${y}`);
		assert.approximately(y.real, expectedOutput, 1e-10);
	});

	it('should handle arbitrary number of outputs', function(){
		const numInputs = 2;
		const numOutputs = 3;
		const p = new Perceptron([numInputs, numOutputs]);
		p.activation = Perceptron.IDENTITY;

		const inputs = [1, 2];
		const weights = [
			0.1, 0.2,
			0.4, 0.5,
			0.7, 0.8,
			0.3, 0.6, 0.9
		];
		p.weights(...weights);

		const y = p.forward(...inputs);
		assert.equal(y.dimensions[0], numOutputs);

		assert.approximately(y[0][0].real, 0.1 * 1 + 0.2 * 2 + 0.3, 1e-10);
		assert.approximately(y[1][0].real, 0.4 * 1 + 0.5 * 2 + 0.6, 1e-10);
		assert.approximately(y[2][0].real, 0.7 * 1 + 0.8 * 2 + 0.9, 1e-10);
	});

	it('should forward propagate correctly with identity activation', function(){
		const p = new Perceptron([2, 1]);
		p.weights(0.5, 0.5, 0.1);
		p.activation = x => x;
		const y = p.forward(1, 1)[0][0];
		// sum = 1*0.5 + 1*0.5 + 1*0.1 = 1.1
		logger.debug(`Forward output: ${y}`);
		assert.strictEqual(y.real, 1.1);
	});

	it('should forward propagate correctly through multiple layers', function(){
		const p = new Perceptron([2, 2, 1]);
		p.activation = Perceptron.IDENTITY;

		// Layer 1 weights (2x2) and biases (2x1)
		// W1 = [[0.5, 0.5], [0.1, 0.1]], B1 = [0.1, 0.1]
		// Layer 2 weights (1x2) and biases (1x1)
		// W2 = [[0.5, 0.5]], B2 = [0.1]
		// Total weights = 4 + 2 + 2 + 1 = 9
		p.weights(
			0.5, 0.5, 0.1, 0.1, // W1
			0.1, 0.1,           // B1
			0.5, 0.5,           // W2
			0.1                 // B2
		);

		const y = p.forward(1, 1)[0][0];
		// Layer 1 hidden state:
		// h1 = 1*0.5 + 1*0.5 + 0.1 = 1.1
		// h2 = 1*0.1 + 1*0.1 + 0.1 = 0.3
		// Layer 2 output:
		// y = 1.1*0.5 + 0.3*0.5 + 0.1 = 0.55 + 0.15 + 0.1 = 0.8
		assert.approximately(y.real, 0.8, 1e-10);
	});

	it('should compute backward gradients correctly for identity/MSE', function(){
		const p = new Perceptron([2, 1]);
		p.actiation = Perceptron.IDENTITY;
		p.weights(0.5, 0.5, 0.1);
		p.activation = x => x;

		const yPred = p.forward(1, 1)[0][0];

		const yTarget = 2;
		p.backward(yTarget);

		// Gradients are private, so we can simulate by doing a manual update and checking effect
		p.update(0.1);
		const newY = p.forward(1, 1)[0][0];
		logger.debug(`Backward/update moved output from ${yPred} to ${newY}`);
		assert(Math.abs(newY.real - yTarget) < Math.abs(yPred.real - yTarget));
	});

	it('should compute backward gradients through multiple layers', function(){
		const p = new Perceptron([1, 1, 1]);
		p.activation = Perceptron.IDENTITY;

		// W1 = [1.0], B1 = [0.0]
		// W2 = [1.0], B2 = [0.0]
		// Total = 1 + 1 + 1 + 1 = 4
		p.weights(1.0, 0.0, 1.0, 0.0);

		const initialY = p.forward(1.0)[0][0];
		assert.strictEqual(initialY.real, 1.0);

		const target = 2.0;
		p.backward([target]);

		const oldWeights = p.weights();

		p.update(0.1);

		const newWeights = p.weights();
		const newY = p.forward(1.0)[0][0];

		logger.debug(`MLP backward move: ${initialY.real} -> ${newY.real}`);

		for(let i = 0; i < oldWeights.length; ++i){
			assert.notEqual(oldWeights[i], newWeights[i], `Weight at index ${i} did not move`);
		}

		assert(Math.abs(newY.real - target) < Math.abs(initialY.real - target));
	});
});

describe('Activation and Loss Functions', function(){
	describe('Activations', function(){
		const testCases = [
			{ name: 'IDENTITY', act: Perceptron.IDENTITY, x: 2.0, expected: 2.0, grad: 1.0 },
			{ name: 'STEP (pos)', act: Perceptron.STEP, x: 0.5, expected: 1.0, grad: 0.0 },
			{ name: 'STEP (neg)', act: Perceptron.STEP, x: -0.5, expected: 0.0, grad: 0.0 },
			{ name: 'STEP (zero)', act: Perceptron.STEP, x: 0.0, expected: 1.0, grad: 0.0 },
			{ name: 'RELU (pos)', act: Perceptron.RELU, x: 1.0, expected: 1.0, grad: 1.0 },
			{ name: 'RELU (neg)', act: Perceptron.RELU, x: -1.0, expected: 0.0, grad: 0.0 },
			{ name: 'RELU (zero)', act: Perceptron.RELU, x: 0.0, expected: 0.0, grad: 0.0 },
			{ name: 'SIGMOID (zero)', act: Perceptron.SIGMOID, x: 0.0, expected: 0.5, grad: 0.25 },
			{
				name: 'SIGMOID (pos)',
				act: Perceptron.SIGMOID,
				x: 1.0,
				expected: 1 / (1 + Math.exp(-1)),
				grad: (1 / (1 + Math.exp(-1))) * (1 - (1 / (1 + Math.exp(-1))))
			},
			{ name: 'TANH (zero)', act: Perceptron.TANH, x: 0.0, expected: 0.0, grad: 1.0 },
			{
				name: 'TANH (pos)',
				act: Perceptron.TANH,
				x: 1.0,
				expected: Math.tanh(1),
				grad: 1 - Math.pow(Math.tanh(1), 2)
			}
		];

		testCases.forEach(({ name, act, x, expected, grad }) => {
			it(`should verify ${name} forward and backward`, function(){
				const dm = DualArray(1, 1, [x]);
				const out = dm.map(act);
				assert.approximately(out.real.data[0], expected, 1e-10);
				out.backprop([1]);
				assert.approximately(dm.grad.data[0], grad, 1e-10);
			});
		});

		it('should verify SOFTMAX Jacobian', function(){
			const x = DualArray(3, 1, [1, 2, 3]);
			const y = Perceptron.SOFTMAX(x);
			const sum = y.real.data.reduce((a, b) => a + b, 0);
			assert.approximately(sum, 1.0, 1e-10);

			const seed = [1, 0, 0];
			y.backprop(seed);

			const y0 = y.real.data[0];
			const y1 = y.real.data[1];
			const y2 = y.real.data[2];

			assert.approximately(x.grad.data[0], y0 * (1 - y0), 1e-10);
			assert.approximately(x.grad.data[1], -y0 * y1, 1e-10);
			assert.approximately(x.grad.data[2], -y0 * y2, 1e-10);
		});

		it('should verify row-wise SOFTMAX on 2D matrices (e.g., for attention maps)', function(){
			const x = DualArray(2, 3, [1, 2, 3, 4, 5, 6]);
			const y = Perceptron.SOFTMAX(x);

			// Each row should sum to 1.0
			const row0Sum = y.real.data[0] + y.real.data[1] + y.real.data[2];
			const row1Sum = y.real.data[3] + y.real.data[4] + y.real.data[5];

			assert.approximately(row0Sum, 1.0, 1e-10);
			assert.approximately(row1Sum, 1.0, 1e-10);

			const seed = DualArray(2, 3, [1, 0, 0, 0, 1, 0]);
			y.backprop(seed);

			// Row 0 gradient check
			const p0_0 = y.real.data[0];
			const p0_1 = y.real.data[1];
			const p0_2 = y.real.data[2];

			assert.approximately(x.grad.data[0], p0_0 * (1 - p0_0), 1e-10);
			assert.approximately(x.grad.data[1], -p0_0 * p0_1, 1e-10);
			assert.approximately(x.grad.data[2], -p0_0 * p0_2, 1e-10);
		});

		it('should forward propagate through a Layer with SOFTMAX activation', function(){
			const l = new Layer(3, 3);
			l.activation = Perceptron.SOFTMAX;
			const input = DualArray(3, 1, [1, 2, 3]);
			l.forward(input);
		});
	});

	describe('Loss Functions', function(){
		const yPredArr = [0.5, 0.8];
		const yTargetArr = [1.0, 0.0];

		it('should verify MSE forward and backward', function(){
			const yPred = DualArray(2, 1, yPredArr);
			const loss = Perceptron.MSE(yPred, yTargetArr);
			const n = yPred.dimensions[0];

			const expected = yPredArr.reduce((sum, p, i) => {
				return sum + 0.5 * Math.pow(p - yTargetArr[i], 2);
			}, 0) / n;

			assert.approximately(loss.real, expected, 1e-10);

			loss.backprop();
			// dL/dy_i = (y_i - t_i) / n
			assert.approximately(yPred.grad.data[0], (0.5 - 1.0) / n, 1e-10);
			assert.approximately(yPred.grad.data[1], (0.8 - 0.0) / n, 1e-10);
		});

		it('should verify MAE forward and backward', function(){
			const yPred = DualArray(2, 1, yPredArr);
			const loss = Perceptron.MAE(yPred, yTargetArr);
			const n = yPred.dimensions[0];

			const expected = yPredArr.reduce((sum, p, i) => {
				return sum + Math.abs(p - yTargetArr[i]);
			}, 0) / n;

			assert.approximately(loss.real, expected, 1e-10);

			loss.backprop();
			// dL/dy_i = sign(y_i - t_i) / n
			assert.approximately(yPred.grad.data[0], -1 / n, 1e-10);
			assert.approximately(yPred.grad.data[1], 1 / n, 1e-10);
		});

		it('should verify HUBER forward and backward', function(){
			const yPred = DualArray(1, 1, [0.5]);
			const yTarget = [1.0];
			const loss = Perceptron.HUBER(yPred, yTarget, 1.0);
			assert.approximately(loss.real, 0.125, 1e-10);
			loss.backprop();
			assert.approximately(yPred.grad.data[0], -0.5, 1e-10);
		});

		it('should verify CROSS_ENTROPY forward and backward', function(){
			const yPred = DualArray(1, 1, [0.5]);
			const yTarget = [1.0];
			const loss = Perceptron.CROSS_ENTROPY(yPred, yTarget);
			assert.approximately(loss.real, Math.log(2), 1e-10);
			loss.backprop();
			assert.approximately(yPred.grad.data[0], -2.0, 1e-10);
		});

		it('should maintain numerical stability in CROSS_ENTROPY with extreme values', function(){
			// Test exactly 0 and 1
			const yPredZero = DualArray(1, 1, [0]);
			const yPredOne = DualArray(1, 1, [1]);
			const yTarget = [1];

			const lossZero = Perceptron.CROSS_ENTROPY(yPredZero, yTarget);
			assert.ok(Number.isFinite(lossZero.real), 'Loss should be finite at yPred=0');
			lossZero.backprop();
			assert.ok(Number.isFinite(yPredZero.grad.data[0]), 'Gradient should be finite at yPred=0');

			const lossOne = Perceptron.CROSS_ENTROPY(yPredOne, yTarget);
			assert.ok(Number.isFinite(lossOne.real), 'Loss should be finite at yPred=1');
			lossOne.backprop();
			assert.ok(Number.isFinite(yPredOne.grad.data[0]), 'Gradient should be finite at yPred=1');

			// Test near epsilon boundary
			const yPredNearZero = DualArray(1, 1, [1e-8]);
			const lossNearZero = Perceptron.CROSS_ENTROPY(yPredNearZero, yTarget);
			assert.ok(Number.isFinite(lossNearZero.real), 'Loss should be finite near 0');
		});
	});
});

describe('Perceptron training + inference', function(){
	before(function(){
		this.numSamples = 1e3;
		this.learningRate = 0.01;
		this.epochs = 50;
	});

	it('should verify that generated data is normalized to [0, 1]', function(){
		const noise = 0.05;
		const { training } = generate3x2Data(100, 1.0, true, noise);
		for(const [x1, x2, x3, [y1, y2]] of training){
			assert.ok(x1 >= 0 && x1 <= 1, `x1 out of range: ${x1}`);
			assert.ok(x2 >= 0 && x2 <= 1, `x2 out of range: ${x2}`);
			assert.ok(x3 >= 0 && x3 <= 1, `x3 out of range: ${x3}`);
			// Allow small overflow due to noise
			assert.ok(y1 >= -noise && y1 <= 1 + noise, `y1 out of range: ${y1}`);
			assert.ok(y2 >= -noise && y2 <= 1 + noise, `y2 out of range: ${y2}`);
		}
	});

	it('should reduce error on test data after training', function(){
		this.timeout(10e3);
		const { training, test } = generate2x1Data(this.numSamples);

		const p = new Perceptron([2, 1]);
		p.activation = Perceptron.IDENTITY;

		function mse(data){
			let sum = 0;
			for(const [x1, x2, yTarget] of data){
				const yPred = p.forward(x1, x2)[0][0];
				const err = yPred.real - yTarget;
				sum += err * err;
			}
			return sum / data.length;
		}

		const initialError = mse(test);

		for(let epoch = 0; epoch < this.epochs; epoch++){
			for(const [x1, x2, yTarget] of training){
				p.forward(x1, x2);
				p.backward(yTarget);
				p.update(this.learningRate);
			}
		}

		const finalError = mse(test);

		logger.info(`Initial MSE: ${initialError.toFixed(4)}, Final MSE: ${finalError.toFixed(4)}`);
		assert(finalError < initialError, `Expected final error < initial error (${finalError} >= ${initialError})`);
	});

	it('should learn both Grade and Fatigue simultaneously', function(){
		this.timeout(10e3);
		const { training, test } = generate3x2Data(this.numSamples);
		const p = new Perceptron([3, 2]);
		p.activation = Perceptron.IDENTITY;

		function mse(data){
			let sum = 0;
			for(const [x1, x2, x3, yTargets] of data){
				const yPred = p.forward(x1, x2, x3);
				const err1 = yPred[0][0].real - yTargets[0];
				const err2 = yPred[1][0].real - yTargets[1];
				sum += (err1 * err1 + err2 * err2) / 2;
			}
			return sum / data.length;
		}

		const initialError = mse(test);

		for(let epoch = 0; epoch < this.epochs; epoch++){
			for(const [x1, x2, x3, yTargets] of training){
				p.forward(x1, x2, x3);
				p.backward(yTargets);
				p.update(this.learningRate);
			}
		}

		const finalError = mse(test);

		logger.info(`Multi-output (3x2) Initial MSE: ${initialError.toFixed(4)}, Final MSE: ${finalError.toFixed(4)}`);
		assert(finalError < initialError, `Expected final error < initial error (${finalError} >= ${initialError})`);
	});

	it('should use trained weights in a new perceptron instance', function(){
		this.timeout(10e3);
		let { training, test } = generate2x1Data(this.numSamples);
		const p1 = new Perceptron([2, 1]);

		function mse(p, data){
			let sum = 0;
			for(const [x1, x2, yTarget] of data){
				const yPred = p.forward(x1, x2)[0][0];
				const err = yPred.real - yTarget;
				sum += err * err;
			}
			return sum / data.length;
		}

		for(let epoch = 0; epoch < this.epochs; epoch++){
			for(const [x1, x2, yTarget] of training){
				p1.forward(x1, x2);
				p1.backward(yTarget);
				p1.update(this.learningRate);
			}
		}

		const trainedError = mse(p1, test);
		const trainedWeights = p1.weights();
		logger.info(`Trained model test MSE: ${trainedError.toFixed(4)}`);

		const p2 = new Perceptron([2, 1]);
		p2.weights(...trainedWeights);

		({ training, test } = generate2x1Data());
		const error = mse(p2, test);

		logger.info(`Transferred model test MSE: ${error.toFixed(4)}`);
		assert((Math.abs(error - trainedError) / trainedError) < 0.15, `Expected transferred model error to be close to trained model error (${error} vs ${trainedError})`);
	});

	it('should solve XOR with a hidden layer (MLP) but fail without one (SLP)', function(){
		this.timeout(10e3);

		const trainingData = [
			{ input: [0, 0], target: [0] },
			{ input: [0, 1], target: [1] },
			{ input: [1, 0], target: [1] },
			{ input: [1, 1], target: [0] }
		];

		// 1. SLP (No hidden layer) - Mathematically cannot solve XOR
		const slp = new Perceptron([2, 1]);
		slp.activation = Perceptron.SIGMOID;

		for(let i = 0; i < 2000; i++){
			const data = trainingData[i % 4];
			slp.forward(...data.input);
			slp.backward(data.target);
			slp.update(0.5);
		}

		// SLP will likely predict ~0.5 for everything as it tries to find a middle ground
		const slpResult = slp.forward(0, 1)[0][0].real;
		logger.debug(`SLP (0,1) prediction: ${slpResult.toFixed(3)}`);
		// We expect it to be far from 1.0 (usually around 0.5)
		assert.ok(slpResult < 0.7, 'SLP should not be able to confidently solve XOR');

		// 2. MLP (Hidden layer) - Can solve XOR
		const mlp = new Perceptron([2, 4, 1]);
		mlp.activation = Perceptron.SIGMOID;

		for(let i = 0; i < 5000; i++){
			const data = trainingData[i % 4];
			mlp.forward(...data.input);
			mlp.backward(data.target);
			mlp.update(0.5);
		}

		const results = trainingData.map(d => mlp.forward(...d.input)[0][0].real);
		logger.debug(`MLP XOR Results: [0,0]->${results[0].toFixed(3)}, [0,1]->${results[1].toFixed(3)}, [1,0]->${results[2].toFixed(3)}, [1,1]->${results[3].toFixed(3)}`);

		assert.approximately(results[0], 0, 0.15, 'MLP should solve XOR [0,0]');
		assert.approximately(results[1], 1, 0.15, 'MLP should solve XOR [0,1]');
		assert.approximately(results[2], 1, 0.15, 'MLP should solve XOR [1,0]');
		assert.approximately(results[3], 0, 0.15, 'MLP should solve XOR [1,1]');
	});
});

