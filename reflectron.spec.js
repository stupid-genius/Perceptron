const { assert } = require('chai');
const Logger = require('log-ng');
const path = require('node:path');
const { generateSequenceData } = require('./datagen.js');
const { DualArray } = require('./Dual.js');
const { Reflectron } = require('./Reflectron.js');
const { Perceptron } = require('./Perceptron.js');

const logger = new Logger(path.basename(__filename));

describe('Reflectron', function(){
	it('should perform a forward pass', function(){
		const dim = 4;
		const r = new Reflectron(dim);

		const x = DualArray(dim, 1, [1, 0, 1, 0]);

		const output = r.forward(x);

		logger.info(`Input vector:\n${x.real.toString()}`);
		logger.info(`Reflectron output:\n${output.real.toString()}`);

		assert.equal(output.dimensions[0], dim);
		assert.equal(output.dimensions[1], 1);
		assert.notDeepEqual(output.real.data, x.real.data);
	});

	it('should allow gradients to flow back to internal projections', function(){
		const dim = 2;
		const r = new Reflectron(dim);
		const x = DualArray(dim, 1, [1, 1]);

		const output = r.forward(x);

		const target = [2, 2];
		const loss = Perceptron.MSE(output, target);

		logger.info(`Initial Loss: ${loss.real.toFixed(4)}`);

		loss.backprop();

		// Verify that gradients were calculated by checking if weights move after update
		const weightsBefore = r.weights().slice();
		const initialLossValue = loss.real;

		r.update(0.1);
		const weightsAfter = r.weights();

		assert.notDeepEqual(weightsBefore, weightsAfter, 'Weights should have moved after backprop + update');

		const secondOutput = r.forward(x);
		const secondLossValue = Perceptron.MSE(secondOutput, target).real;

		logger.info(`Initial Loss: ${initialLossValue.toFixed(6)}, Loss after update: ${secondLossValue.toFixed(6)}`);

		assert.ok(secondLossValue < initialLossValue, 'Loss should decrease after one update step');
		assert.notDeepEqual(output.real.data, secondOutput.real.data, 'Output should have moved');
	});

	it('should learn a simple scaling transformation', function(){
		this.timeout(5000);
		const dim = 3;
		const r = new Reflectron(dim);

		const input = [1, 0.5, -1];
		const target = [2, 1, -2]; // We want it to learn to double the input

		let initialLoss = 0;

		// Training loop
		for(let i = 0; i < 100; i++){
			const x = DualArray(dim, 1, input);
			const y = r.forward(x);
			const loss = Perceptron.MSE(y, target);

			if(i === 0) initialLoss = loss.real;

			loss.backprop();
			r.update(0.01);
			y.zeroGrads();
		}
		const finalOutput = r.forward(DualArray(dim, 1, input));
		const finalLoss = Perceptron.MSE(finalOutput, target).real;

		logger.info(`Scaling Task: Initial Loss: ${initialLoss.toFixed(6)}, Final Loss: ${finalLoss.toFixed(6)}`);
		logger.info(`Final Output:\n${finalOutput.real.toString()}`);

		assert.ok(finalLoss < initialLoss, 'Reflectron failed to converge on scaling task');
	});

	it('should perform a forward pass with a sequence input', function(){
		const dim = 4;
		const seqLen = 3;
		const r = new Reflectron(dim);

		const x = DualArray(dim, seqLen, [
			1, 0, -1,
			0, 1, 0,
			1, 1, 1,
			0, 0, -1
		]);

		const output = r.forward(x);

		logger.info(`Sequence input (${dim}x${seqLen}):\n${x.real.toString()}`);
		logger.info(`Reflectron sequence output:\n${output.real.toString()}`);

		assert.equal(output.dimensions[0], dim, 'Output rows should match dim');
		assert.equal(output.dimensions[1], seqLen, 'Output columns should match seqLen');
		assert.notDeepEqual(output.real.data, x.real.data, 'Output should differ from input');
	});

	it('should allow gradients to flow back through a sequence', function(){
		const dim = 2;
		const seqLen = 2;
		const r = new Reflectron(dim);

		const x = DualArray(dim, seqLen, [1, 0, 0, 1]);
		const output = r.forward(x);

		const target = DualArray(dim, seqLen, [2, 0, 0, 2]);
		const loss = Perceptron.MSE(output, target);

		logger.info(`Sequence gradient test - Initial Loss: ${loss.real.toFixed(4)}`);

		loss.backprop();

		const weightsBefore = r.weights().slice();
		r.update(0.1);
		const weightsAfter = r.weights();

		assert.notDeepEqual(weightsBefore, weightsAfter, 'Weights should have moved after backprop + update');

		const secondOutput = r.forward(DualArray(dim, seqLen, [1, 0, 0, 1]));
		const secondLoss = Perceptron.MSE(secondOutput, target).real;

		logger.info(`Sequence gradient test - Loss after update: ${secondLoss.toFixed(4)}`);
		assert.ok(secondLoss < loss.real, 'Loss should decrease after one update step');
	});

	it('should learn a sequence transformation', function(){
		this.timeout(5000);
		const dim = 2;
		const seqLen = 3;
		const r = new Reflectron(dim);

		// Input: 3-token sequence, each token is 2D
		const input = [1, 0, -1, 0, 1, 0];
		// Target: we want the network to learn a contextual transformation
		const target = DualArray(dim, seqLen, [2, 0, -2, 0, 2, 0]);

		let initialLoss = 0;

		for(let i = 0; i < 200; i++){
			const x = DualArray(dim, seqLen, input);
			const y = r.forward(x);
			const loss = Perceptron.MSE(y, target);

			if(i === 0){
				initialLoss = loss.real;
			}

			loss.backprop();
			r.update(0.01);
			y.zeroGrads();
		}

		const finalOutput = r.forward(DualArray(dim, seqLen, input));
		const finalLoss = Perceptron.MSE(finalOutput, target).real;

		logger.info(`Sequence learning: Initial Loss: ${initialLoss.toFixed(6)}, Final Loss: ${finalLoss.toFixed(6)}`);
		logger.info(`Final sequence output:\n${finalOutput.real.toString()}`);

		assert.ok(finalLoss < initialLoss, 'Reflectron failed to converge on sequence transformation task');
	});
});

describe('Reflectron training + inference', function(){
	before(function(){
		this.dim = 1;
		this.seqLen = 4;
		this.numSamples = 200;
		this.learningRate = 0.02;
		this.epochs = 60;
	});

	function evaluateMse(model, data, dim, seqLen){
		let sum = 0;
		for(const { input, target } of data){
			const prediction = model.forward(DualArray(dim, seqLen, input));
			sum += Perceptron.MSE(prediction, DualArray(dim, seqLen, target)).real;
		}
		return sum / data.length;
	}

	function evaluateInputMse(data, dim, seqLen){
		let sum = 0;
		for(const { input, target } of data){
			for(let i = 0; i < dim * seqLen; i++){
				const difference = input[i] - target[i];
				sum += 0.5 * difference * difference / (dim * seqLen);
			}
		}
		return sum / data.length;
	}

	function withSeed(seed, callback){
		const originalRandom = Math.random;
		let state = seed;
		Math.random = () => {
			state = (state * 16807) % 2147483647;
			return (state - 1) / 2147483646;
		};
		try{
			return callback();
		}finally{
			Math.random = originalRandom;
		}
	}

	function train(model, data, dim, seqLen, learningRate, epochs){
		for(let epoch = 0; epoch < epochs; epoch++){
			for(const { input, target } of data){
				const prediction = model.forward(DualArray(dim, seqLen, input));
				const loss = Perceptron.MSE(prediction, DualArray(dim, seqLen, target));
				loss.backprop();
				model.update(learningRate);
				prediction.zeroGrads();
			}
		}
	}

	it('should generate noisy sensor readings with clean shared targets', function(){
		const noiseRange = 0.05;
		const { training, test } = generateSequenceData(40, this.dim, this.seqLen, 0.75, true, noiseRange);

		assert.equal(training.length, 30);
		assert.equal(test.length, 10);

		for(const { input, target } of [...training, ...test]){
			assert.equal(input.length, this.dim * this.seqLen);
			assert.equal(target.length, this.dim * this.seqLen);
			for(let i = 0; i < this.dim; i++){
				const cleanReading = target[i * this.seqLen];
				assert.ok(cleanReading >= 0 && cleanReading <= 1);
				for(let j = 0; j < this.seqLen; j++){
					const index = i * this.seqLen + j;
					assert.equal(target[index], cleanReading);
					assert.ok(Math.abs(input[index] - cleanReading) <= noiseRange);
				}
			}
		}
	});

	it('should learn to recover clean readings from noisy sensor sequences', function(){
		this.timeout(20e3);
		const { training, test, model } = withSeed(173, () => {
			const data = generateSequenceData(
				this.numSamples, this.dim, this.seqLen, 0.75, true, 0.4
			);
			return { ...data, model: new Reflectron(this.dim) };
		});
		const noisyInputError = evaluateInputMse(test, this.dim, this.seqLen);

		train(model, training, this.dim, this.seqLen, this.learningRate, this.epochs);

		const finalError = evaluateMse(model, test, this.dim, this.seqLen);

		logger.info(`Sensor denoising MSE: noisy input ${noisyInputError.toFixed(6)} -> model ${finalError.toFixed(6)}`);
		assert(finalError < noisyInputError, `Expected model to improve on noisy input (${finalError} >= ${noisyInputError})`);
	});
});
