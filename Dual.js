const Logger = require('log-ng');
const path = require('node:path');
const { Matrix, Array2D } = require('./Matrix.js');

const logger = new Logger(path.basename(__filename));

/**
 * Internal utility to traverse the computation graph in topological order
 * @param {DualNumber|DualMatrix} root - The starting node
 * @param {Set} visited - Set to keep track of visited nodes
 * @param {function} callback - Function to call on each node
 */
function traverse(root, visited, callback){
	const stack = [[root, 0]];

	while(stack.length > 0){
		const entry = stack[stack.length - 1];
		const node = entry[0];
		const pIdx = entry[1];

		if(visited.has(node)){
			stack.pop();
			continue;
		}

		if(pIdx < node.parents.length){
			entry[1]++;
			stack.push([node.parents[pIdx], 0]);
		}else{
			visited.add(node);
			callback(node);
			stack.pop();
		}
	}
}

/**
 * DualNumber constructor for automatic differentiation
 * @param {number} [real=0] - The real part
 * @param {number} [dual=0] - The dual part (seed for derivative)
 *
 * @example
 * // Forward Mode Differentiation:
 * // f(x) = x^2 + 2x + 1, f'(x) = 2x + 2
 * // For x = 3: f(3) = 16, f'(3) = 8
 * const x = DualNumber(3, 1); // seed dual with 1 for f'(x)
 * const f = x.mul(x).add(x.mul(2)).add(1);
 * console.log(f.real); // 16
 * console.log(f.dual); // 8
 *
 * @example
 * // Backward Mode (Reverse) Differentiation:
 * // Use for multiple inputs or complex graphs
 * const a = DualNumber(3);
 * const b = DualNumber(2);
 * const out = a.mul(a).add(a.mul(b)); // f(a, b) = a^2 + ab
 * out.backprop();
 * console.log(a.grad); // df/da = 2a + b = 2(3) + 2 = 8
 * console.log(b.grad); // df/db = a = 3
 */
function DualNumber(real = 0, dual = 0){
	if(!new.target){
		return new DualNumber(...arguments);
	}

	Object.defineProperties(this, {
		real: {
			value: real,
			writable: true
		},
		dual: {
			value: dual,
			writable: true
		},
		grad: {
			value: 0,
			writable: true
		},
		add: {
			value: function(dualB){
				if(!(dualB instanceof DualNumber)){
					dualB = DualNumber(dualB, 0);
				}

				const sum = new DualNumber(
					this.real + dualB.real,
					this.dual + dualB.dual
				);
				sum.backward = () => {
					this.grad += sum.grad;
					dualB.grad += sum.grad;
				};

				sum.parents.push(this, dualB);
				return sum;
			}
		},
		sub: {
			value: function(dualB){
				if(!(dualB instanceof DualNumber)){
					dualB = DualNumber(dualB, 0);
				}

				const diff =  DualNumber(
					this.real - dualB.real,
					this.dual - dualB.dual
				);
				diff.backward = () => {
					this.grad += diff.grad;
					dualB.grad -= diff.grad;
				};

				diff.parents.push(this, dualB);
				return diff;
			}
		},
		mul: {
			value: function(dualB){
				if(!(dualB instanceof DualNumber)){
					dualB = DualNumber(dualB, 0);
				}

				const prod = DualNumber(
					this.real * dualB.real,
					this.real * dualB.dual + this.dual * dualB.real
				);
				prod.backward = () => {
					this.grad += dualB.real * prod.grad;
					dualB.grad += this.real * prod.grad;
				};

				prod.parents.push(this, dualB);
				return prod;
			}
		},
		div: {
			value: function(dualB){
				if(!(dualB instanceof DualNumber)){
					dualB = DualNumber(dualB, 0);
				}

				const quotient = DualNumber(
					this.real / dualB.real,
					(this.dual * dualB.real - this.real * dualB.dual) / (dualB.real * dualB.real)
				);
				quotient.backward = () => {
					this.grad += (1 / dualB.real) * quotient.grad;
					dualB.grad += (-this.real / (dualB.real * dualB.real)) * quotient.grad;
				};

				quotient.parents.push(this, dualB);
				return quotient;
			}
		},
		pow: {
			value: function(exponent){
				const powReal = Math.pow(this.real, exponent);
				const powDual = DualNumber(
					powReal,
					exponent * Math.pow(this.real, exponent - 1) * this.dual
				);
				powDual.backward = () => {
					this.grad += exponent * Math.pow(this.real, exponent - 1) * powDual.grad;
				};

				powDual.parents.push(this);
				return powDual;
			}
		},
		exp: {
			value: function(){
				const expValue = Math.exp(this.real);
				const expDual = DualNumber(
					expValue,
					expValue * this.dual
				);
				expDual.backward = () => {
					this.grad += expValue * expDual.grad;
				};

				expDual.parents.push(this);
				return expDual;
			}
		},
		log: {
			value: function(){
				const logDual = DualNumber(
					Math.log(this.real),
					this.dual / this.real
				);
				logDual.backward = () => {
					this.grad += (1 / this.real) * logDual.grad;
				};

				logDual.parents.push(this);
				return logDual;
			}
		},
		abs: {
			value: function(){
				const absDual = DualNumber(Math.abs(this.real), (this.real >= 0 ? 1 : -1) * this.dual);
				absDual.backward = () => {
					this.grad += (this.real >= 0 ? 1 : -1) * absDual.grad;
				};

				absDual.parents.push(this);
				return absDual;
			}
		},
		// sign: {
		// 	value: function(){
		// 		const out = DualNumber(this.real === 0 ? 0 : (this.real > 0 ? 1 : -1), 0);
		// 		out.backward = () => {
		// 			this.grad += 0;
		// 		};
		// 		out.parents.push(this);
		// 		return out;
		// 	}
		// },
		clip: {
			value: function(low, high){
				return this.max(low).min(high);
			}
		},
		max: {
			// TODO use spread operator to handle multiple args
			value: function(dualB){
				if(!(dualB instanceof DualNumber)){
					dualB = DualNumber(dualB, 0);
				}

				const max = DualNumber(
					this.real > dualB.real ? this.real : dualB.real,
					this.real > dualB.real ? this.dual : dualB.dual
				);
				max.backward = () => {
					if(this.real > dualB.real){
						this.grad += max.grad;
					}else if(dualB.real > this.real){
						dualB.grad += max.grad;
					}else{
						this.grad += max.grad * 0.5;
						dualB.grad += max.grad * 0.5;
					}
				};

				max.parents.push(this, dualB);
				return max;
			}
		},
		min: {
			// TODO use spread operator to handle multiple args
			value: function(dualB){
				if(!(dualB instanceof DualNumber)){
					dualB = DualNumber(dualB, 0);
				}

				const min = DualNumber(
					this.real < dualB.real ? this.real : dualB.real,
					this.real < dualB.real ? this.dual : dualB.dual
				);
				min.backward = () => {
					if(this.real < dualB.real){
						this.grad += min.grad;
					}else if(dualB.real < this.real){
						dualB.grad += min.grad;
					}else{
						this.grad += min.grad * 0.5;
						dualB.grad += min.grad * 0.5;
					}
				};

				min.parents.push(this, dualB);
				return min;
			}
		},
		parents: {
			value: []
		},
		zeroGrads: {
			value: function(){
				traverse(this, new Set(), (node) => {
					if(node.grad instanceof Matrix){
						node.grad.data.fill(0);
					}else{
						node.grad = 0;
					}
				});
			}
		},
		backprop: {
			value: function(seed = 1){
				const topo = [];
				traverse(this, new Set(), (node) => {
					topo.push(node);
				});

				this.grad += seed;

				for(let i = topo.length - 1; i >= 0; --i){
					const node = topo[i];
					node.backward?.();
				}
			}
		}
	});
}

/**
 * DualMatrix constructor for matrix operations with automatic differentiation
 * @param {number} m - Number of rows
 * @param {number} n - Number of columns
 * @param {Float64Array|Array<number>} [dataArray] - Flattened data (row-major)
 */
function DualMatrix(m, n, dataArray, dualArray){
	if(!new.target){
		return new DualMatrix(...arguments);
	}

	const real = Matrix(m, n, dataArray);
	const dual = Matrix(m, n, dualArray);
	const grad = Matrix(m, n); // initialized to zeros

	Object.defineProperties(this, {
		real: {
			value: real
		},
		dual: {
			value: dual
		},
		grad: {
			value: grad
		},
		parents: {
			value: []
		},
		dimensions: {
			get: () => [m, n]
		},
		add: {
			value: function(other){
				if(!(other instanceof DualMatrix)){
					throw new Error('DualMatrix addition only supports DualMatrix for now');
				}

				const sumReal = this.real.add(other.real);
				const sumDual = this.dual.add(other.dual);
				const sum = DualMatrix(sumReal.dimensions[0], sumReal.dimensions[1], sumReal.data, sumDual.data);

				sum.backward = () => {
					const [mO, nO] = other.dimensions;

					for(let i = 0; i < this.grad.data.length; ++i){
						this.grad.data[i] += sum.grad.data[i];
					}

					if(mO === m && nO === n){
						for(let i = 0; i < other.grad.data.length; ++i){
							other.grad.data[i] += sum.grad.data[i];
						}
					}
				};

				sum.parents.push(this, other);
				return sum;
			}
		},
		sub: {
			value: function(other){
				if(!(other instanceof DualMatrix)){
					throw new Error('DualMatrix subtraction only supports DualMatrix for now');
				}

				const diffReal = this.real.sub(other.real);
				const diffDual = this.dual.sub(other.dual);
				const diff = DualMatrix(diffReal.dimensions[0], diffReal.dimensions[1], diffReal.data, diffDual.data);

				diff.backward = () => {
					const [mO, nO] = other.dimensions;

					for(let i = 0; i < this.grad.data.length; ++i){
						this.grad.data[i] += diff.grad.data[i];
					}

					if(mO === m && nO === n){
						for(let i = 0; i < other.grad.data.length; ++i){
							other.grad.data[i] -= diff.grad.data[i];
						}
					}
				};

				diff.parents.push(this, other);
				return diff;
			}
		},
		mul: {
			value: function(other){
				if(!(other instanceof DualMatrix)){
					throw new Error('DualMatrix multiplication only supports DualMatrix for now');
				}

				// Forward Mode: D(AB) = (DA)B + A(DB)
				const prodReal = this.real.mul(other.real);
				const prodDual = this.dual.mul(other.real).add(this.real.mul(other.dual));
				const prod = DualMatrix(m, other.real.dimensions[1], prodReal.data, prodDual.data);

				prod.backward = () => {
					// Matrix Calculus:
					// If Y = A * B, then:
					// gradA += gradY * B^T
					// gradB += A^T * gradY
					const gradA = prod.grad.mul(other.real.transpose());
					const gradB = this.real.transpose().mul(prod.grad);

					for(let i = 0; i < this.grad.data.length; ++i){
						this.grad.data[i] += gradA.data[i];
					}
					for(let i = 0; i < other.grad.data.length; ++i){
						other.grad.data[i] += gradB.data[i];
					}
				};

				prod.parents.push(this, other);
				return prod;
			}
		},
		transpose: {
			value: function(){
				const out = DualMatrix(n, m, this.real.transpose().data, this.dual.transpose().data);
				out.backward = () => {
					const gradT = out.grad.transpose();
					for(let i = 0; i < this.grad.data.length; ++i){
						this.grad.data[i] += gradT.data[i];
					}
				};
				out.parents.push(this);
				return out;
			}
		},
		map: {
			value: function(fn){
				if(fn.f && fn.df){
					const outReal = new Float64Array(m * n);
					const outDual = new Float64Array(m * n);
					for(let i = 0; i < m * n; i++){
						outReal[i] = fn.f(this.real.data[i]);
						outDual[i] = fn.df(this.real.data[i]) * this.dual.data[i];
					}

					const out = DualMatrix(m, n, outReal, outDual);
					out.backward = () => {
						for(let i = 0; i < m * n; i++){
							this.grad.data[i] += fn.df(this.real.data[i]) * out.grad.data[i];
						}
					};

					out.parents.push(this);
					return out;
				}

				const outData = new Float64Array(m * n);
				const outDualData = new Float64Array(m * n);
				const innerResults = [];

				for(let i = 0; i < m * n; ++i){
					const dn = DualNumber(this.real.data[i], this.dual.data[i]);
					const res = fn(dn);
					outData[i] = res.real;
					outDualData[i] = res.dual;
					innerResults.push({ dn, res });
				}

				const out = DualMatrix(m, n, outData, outDualData);
				out.backward = () => {
					for(let i = 0; i < m * n; ++i){
						const { dn, res } = innerResults[i];
						res.backprop(out.grad.data[i]);
						this.grad.data[i] += dn.grad;
					}
				};

				out.parents.push(this);
				return out;
			}
		},
		toString: {
			value: function(){
				return `DualMatrix(${m}x${n}):\nReal:\n${this.real.toString()}\nGrad:\n${this.grad.toString()}`;
			}
		},
		zeroGrads: {
			value: function(){
				traverse(this, new Set(), (node) => {
					// Handle both DualNumber (scalar .grad) and DualMatrix (matrix .grad)
					if(node.grad instanceof Matrix){
						node.grad.data.fill(0);
					}else{
						node.grad = 0;
					}
				});
			}
		},
		backprop: {
			value: function(seed){
				const topo = [];
				traverse(this, new Set(), (node) => {
					topo.push(node);
				});

				if(!seed){
					// Default to a matrix of ones if no seed is provided
					seed = Matrix(m, n, new Float64Array(m * n).fill(1));
				}

				if(seed instanceof DualMatrix || seed instanceof DualArray){
					seed = seed.real;
				}

				if(seed instanceof Matrix || seed instanceof Array2D){
					if(seed.dimensions[0] !== m || seed.dimensions[1] !== n){
						throw new Error('Seed matrix dimensions do not match matrix dimensions');
					}
					for(let i = 0; i < grad.data.length; ++i){
						grad.data[i] += seed.data[i];
					}
				}else{
					if(Array.isArray(seed) || seed instanceof Float64Array){
						if(seed.length !== m * n){
							throw new Error('Seed array length does not match matrix dimensions');
						}
						for(let i = 0; i < grad.data.length; ++i){
							grad.data[i] += seed[i];
						}
					}else{
						for(let i = 0; i < grad.data.length; ++i){
							grad.data[i] += seed;
						}
					}
				}

				for(let i = topo.length - 1; i >= 0; --i){
					const node = topo[i];
					node.backward?.();
				}
			}
		}
	});

	const indexable = new Proxy(this, {
		get(target, prop, receiver){
			if(typeof prop === 'string'){
				const row = Number(prop);
				if(!Number.isNaN(row) && row >= 0 && row < m){
					return new Proxy({}, {
						get(_, colProp){
							if(typeof colProp === 'string'){
								const col = Number(colProp);
								if(!Number.isNaN(col) && col >= 0 && col < n){
									const index = row * n + col;
									const out = DualNumber(target.real.data[index], target.dual.data[index]);
									out.backward = () => {
										target.grad.data[index] += out.grad;
									};
									out.parents.push(target);
									return out;
								}
							}
							return undefined;
						}
					});
				}
			}
			return Reflect.get(target, prop, receiver);
		}
	});

	return indexable;
}

/**
 * DualArray constructor for array programming operations with automatic differentiation
 * @param {number} m - Number of rows
 * @param {number} n - Number of columns
 * @param {Float64Array|Array<number>} [dataArray] - Flattened data (row-major)
 * @param {Float64Array|Array<number>} [dualArray] - Flattened dual data
 */
function DualArray(m, n, dataArray, dualArray){
	if(!new.target){
		return new DualArray(...arguments);
	}

	const real = Array2D(m, n, dataArray);
	const dual = Array2D(m, n, dualArray);
	const grad = Array2D(m, n); // initialized to zeros

	Object.defineProperties(this, {
		real: {
			value: real
		},
		dual: {
			value: dual
		},
		grad: {
			value: grad
		},
		parents: {
			value: []
		},
		dimensions: {
			get: () => [m, n]
		},
		add: {
			value: function(other){
				if(!(other instanceof DualArray)){
					throw new Error('DualArray addition only supports DualArray for now');
				}

				const sumReal = this.real.add(other.real);
				const sumDual = this.dual.add(other.dual);
				const sum = DualArray(sumReal.dimensions[0], sumReal.dimensions[1], sumReal.data, sumDual.data);

				sum.backward = () => {
					const [mO, nO] = other.dimensions;

					// Gradient for 'this'
					for(let i = 0; i < this.grad.data.length; ++i){
						this.grad.data[i] += sum.grad.data[i];
					}

					// Gradient for 'other' (Handles broadcasting reduction)
					if(mO === m && nO === n){
						for(let i = 0; i < other.grad.data.length; ++i){
							other.grad.data[i] += sum.grad.data[i];
						}
					}else if(mO === m && nO === 1){
						for(let i = 0; i < m; i++){
							for(let j = 0; j < n; j++){
								other.grad.data[i] += sum.grad.data[i * n + j];
							}
						}
					}else if(mO === 1 && nO === n){
						for(let i = 0; i < m; i++){
							for(let j = 0; j < n; j++){
								other.grad.data[j] += sum.grad.data[i * n + j];
							}
						}
					}
				};

				sum.parents.push(this, other);
				return sum;
			}
		},
		sub: {
			value: function(other){
				if(!(other instanceof DualArray)){
					throw new Error('DualArray subtraction only supports DualArray for now');
				}

				const diffReal = this.real.sub(other.real);
				const diffDual = this.dual.sub(other.dual);
				const diff = DualArray(diffReal.dimensions[0], diffReal.dimensions[1], diffReal.data, diffDual.data);

				diff.backward = () => {
					const [mO, nO] = other.dimensions;

					for(let i = 0; i < this.grad.data.length; ++i){
						this.grad.data[i] += diff.grad.data[i];
					}

					if(mO === m && nO === n){
						for(let i = 0; i < other.grad.data.length; ++i){
							other.grad.data[i] -= diff.grad.data[i];
						}
					}else if(mO === m && nO === 1){
						for(let i = 0; i < m; i++){
							for(let j = 0; j < n; j++){
								other.grad.data[i] -= diff.grad.data[i * n + j];
							}
						}
					}else if(mO === 1 && nO === n){
						for(let i = 0; i < m; i++){
							for(let j = 0; j < n; j++){
								other.grad.data[j] -= diff.grad.data[i * n + j];
							}
						}
					}
				};

				diff.parents.push(this, other);
				return diff;
			}
		},
		mul: {
			value: function(other){
				if(!(other instanceof DualArray)){
					throw new Error('DualArray multiplication only supports DualArray for now');
				}

				const prodReal = this.real.mul(other.real);
				const prodDual = this.dual.mul(other.real).add(this.real.mul(other.dual));
				const prod = DualArray(m, other.real.dimensions[1], prodReal.data, prodDual.data);

				prod.backward = () => {
					const gradA = prod.grad.mul(other.real.transpose());
					const gradB = this.real.transpose().mul(prod.grad);

					for(let i = 0; i < this.grad.data.length; ++i){
						this.grad.data[i] += gradA.data[i];
					}
					for(let i = 0; i < other.grad.data.length; ++i){
						other.grad.data[i] += gradB.data[i];
					}
				};

				prod.parents.push(this, other);
				return prod;
			}
		},
		multiply: {
			value: function(other){
				if(!(other instanceof DualArray)){
					throw new Error('DualArray element-wise multiplication only supports DualArray for now');
				}

				const [mB, nB] = other.dimensions;
				const prodReal = this.real.multiply(other.real);
				const prodDual = new Float64Array(m * n);

				for(let i = 0; i < m; i++){
					for(let j = 0; j < n; j++){
						const idx = i * n + j;
						const idxO = (mB === 1 ? 0 : i) * nB + (nB === 1 ? 0 : j);
						prodDual[idx] = this.real.data[idx] * other.dual.data[idxO] + this.dual.data[idx] * other.real.data[idxO];
					}
				}

				const prod = DualArray(m, n, prodReal.data, prodDual);

				prod.backward = () => {
					for(let i = 0; i < m; i++){
						for(let j = 0; j < n; j++){
							const idx = i * n + j;
							const idxO = (mB === 1 ? 0 : i) * nB + (nB === 1 ? 0 : j);

							this.grad.data[idx] += prod.grad.data[idx] * other.real.data[idxO];

							if(mB === m && nB === n){
								other.grad.data[idx] += prod.grad.data[idx] * this.real.data[idx];
							}else if(mB === m && nB === 1){
								other.grad.data[i] += prod.grad.data[idx] * this.real.data[idx];
							}else if(mB === 1 && nB === n){
								other.grad.data[j] += prod.grad.data[idx] * this.real.data[idx];
							}
						}
					}
				};

				prod.parents.push(this, other);
				return prod;
			}
		},
		transpose: {
			value: function(){
				const out = DualArray(n, m, this.real.transpose().data, this.dual.transpose().data);
				out.backward = () => {
					const gradT = out.grad.transpose();
					for(let i = 0; i < this.grad.data.length; ++i){
						this.grad.data[i] += gradT.data[i];
					}
				};
				out.parents.push(this);
				return out;
			}
		},
		max: {
			value: function(other){
				if(!(other instanceof DualArray)){
					throw new Error('DualArray max only supports DualArray for now');
				}

				const outReal = this.real.max(other.real);
				const outDual = new Float64Array(m * n);
				for(let i = 0; i < m * n; i++){
					// Simple forward AD for max: D(max(a, b)) = (a > b) ? Da : Db
					// Note: Array2D.max handles broadcasting in its forward pass
				}
				// Correct forward dual:
				const [mO, nO] = other.dimensions;
				for(let i = 0; i < m; i++){
					for(let j = 0; j < n; j++){
						const idx = i * n + j;
						const idxO = (mO === 1 ? 0 : i) * nO + (nO === 1 ? 0 : j);
						outDual[idx] = this.real.data[idx] > other.real.data[idxO] ? this.dual.data[idx] : other.dual.data[idxO];
					}
				}

				const out = DualArray(m, n, outReal.data, outDual);
				out.backward = () => {
					const [mO, nO] = other.dimensions;
					for(let i = 0; i < m; i++){
						for(let j = 0; j < n; j++){
							const idx = i * n + j;
							const idxO = (mO === 1 ? 0 : i) * nO + (nO === 1 ? 0 : j);
							if(this.real.data[idx] > other.real.data[idxO]){
								this.grad.data[idx] += out.grad.data[idx];
							}else if(other.real.data[idxO] > this.real.data[idx]){
								other.grad.data[idxO] += out.grad.data[idx];
							}else{
								this.grad.data[idx] += out.grad.data[idx] * 0.5;
								other.grad.data[idxO] += out.grad.data[idx] * 0.5;
							}
						}
					}
				};

				out.parents.push(this, other);
				return out;
			}
		},
		min: {
			value: function(other){
				if(!(other instanceof DualArray)){
					throw new Error('DualArray min only supports DualArray for now');
				}

				const outReal = this.real.min(other.real);
				const outDual = new Float64Array(m * n);
				const [mO, nO] = other.dimensions;
				for(let i = 0; i < m; i++){
					for(let j = 0; j < n; j++){
						const idx = i * n + j;
						const idxO = (mO === 1 ? 0 : i) * nO + (nO === 1 ? 0 : j);
						outDual[idx] = this.real.data[idx] < other.real.data[idxO] ? this.dual.data[idx] : other.dual.data[idxO];
					}
				}

				const out = DualArray(m, n, outReal.data, outDual);
				out.backward = () => {
					const [mO, nO] = other.dimensions;
					for(let i = 0; i < m; i++){
						for(let j = 0; j < n; j++){
							const idx = i * n + j;
							const idxO = (mO === 1 ? 0 : i) * nO + (nO === 1 ? 0 : j);
							if(this.real.data[idx] < other.real.data[idxO]){
								this.grad.data[idx] += out.grad.data[idx];
							}else if(other.real.data[idxO] < this.real.data[idx]){
								other.grad.data[idxO] += out.grad.data[idx];
							}else{
								this.grad.data[idx] += out.grad.data[idx] * 0.5;
								other.grad.data[idxO] += out.grad.data[idx] * 0.5;
							}
						}
					}
				};

				out.parents.push(this, other);
				return out;
			}
		},
		sum: {
			value: function(axis){
				const sumReal = this.real.sum(axis);
				const sumDual = this.dual.sum(axis);
				const sum = DualArray(sumReal.dimensions[0], sumReal.dimensions[1], sumReal.data, sumDual.data);

				sum.backward = () => {
					if(axis === 0){
						for(let i = 0; i < m; i++){
							for(let j = 0; j < n; j++){
								this.grad.data[i * n + j] += sum.grad.data[j];
							}
						}
					}else if(axis === 1){
						for(let i = 0; i < m; i++){
							for(let j = 0; j < n; j++){
								this.grad.data[i * n + j] += sum.grad.data[i];
							}
						}
					}else{
						const g = sum.grad.data[0];
						for(let i = 0; i < m * n; i++){
							this.grad.data[i] += g;
						}
					}
				};

				sum.parents.push(this);
				return sum;
			}
		},
		map: {
			value: function(fn){
				if(fn.f && fn.df){
					const outReal = new Float64Array(m * n);
					const outDual = new Float64Array(m * n);
					for(let i = 0; i < m * n; i++){
						outReal[i] = fn.f(this.real.data[i]);
						outDual[i] = fn.df(this.real.data[i]) * this.dual.data[i];
					}

					const out = DualArray(m, n, outReal, outDual);
					out.backward = () => {
						for(let i = 0; i < m * n; i++){
							this.grad.data[i] += fn.df(this.real.data[i]) * out.grad.data[i];
						}
					};

					out.parents.push(this);
					return out;
				}

				const outData = new Float64Array(m * n);
				const outDualData = new Float64Array(m * n);
				const innerResults = [];

				for(let i = 0; i < m * n; ++i){
					const dn = DualNumber(this.real.data[i], this.dual.data[i]);
					const res = fn(dn);
					outData[i] = res.real;
					outDualData[i] = res.dual;
					innerResults.push({ dn, res });
				}

				const out = DualArray(m, n, outData, outDualData);
				out.backward = () => {
					for(let i = 0; i < m * n; ++i){
						const { dn, res } = innerResults[i];
						res.backprop(out.grad.data[i]);
						this.grad.data[i] += dn.grad;
					}
				};

				out.parents.push(this);
				return out;
			}
		},
		toString: {
			value: function(){
				return `DualArray(${m}x${n}):\nReal:\n${this.real.toString()}\nGrad:\n${this.grad.toString()}`;
			}
		},
		zeroGrads: {
			value: function(){
				traverse(this, new Set(), (node) => {
					if(node.grad instanceof Matrix || node.grad instanceof Array2D){
						node.grad.data.fill(0);
					}else{
						node.grad = 0;
					}
				});
			}
		},
		backprop: {
			value: function(seed){
				const topo = [];
				traverse(this, new Set(), (node) => {
					topo.push(node);
				});

				if(!seed){
					seed = Array2D(m, n, new Float64Array(m * n).fill(1));
				}

				if(seed instanceof DualMatrix || seed instanceof DualArray){
					seed = seed.real;
				}

				if(seed instanceof Matrix || seed instanceof Array2D){
					if(seed.dimensions[0] !== m || seed.dimensions[1] !== n){
						throw new Error('Seed dimensions do not match dimensions');
					}
					for(let i = 0; i < grad.data.length; ++i){
						grad.data[i] += seed.data[i];
					}
				}else if(Array.isArray(seed) || seed instanceof Float64Array){
					if(seed.length !== m * n){
						throw new Error('Seed array length does not match dimensions');
					}
					for(let i = 0; i < grad.data.length; ++i){
						grad.data[i] += seed[i];
					}
				}else{
					for(let i = 0; i < grad.data.length; ++i){
						grad.data[i] += seed;
					}
				}

				for(let i = topo.length - 1; i >= 0; --i){
					const node = topo[i];
					node.backward?.();
				}
			}
		}
	});

	const indexable = new Proxy(this, {
		get(target, prop, receiver){
			if(typeof prop === 'string'){
				const row = Number(prop);
				if(!Number.isNaN(row) && row >= 0 && row < m){
					return new Proxy({}, {
						get(_, colProp){
							if(typeof colProp === 'string'){
								const col = Number(colProp);
								if(!Number.isNaN(col) && col >= 0 && col < n){
									const index = row * n + col;
									const out = DualNumber(target.real.data[index], target.dual.data[index]);
									out.backward = () => {
										target.grad.data[index] += out.grad;
									};
									out.parents.push(target);
									return out;
								}
							}
							return undefined;
						}
					});
				}
			}
			return Reflect.get(target, prop, receiver);
		}
	});

	return indexable;
}

module.exports = {
	DualNumber,
	DualMatrix,
	DualArray
};

