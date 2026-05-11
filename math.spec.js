const {assert} = require('chai');
const Logger = require('log-ng');
const path = require('node:path');
const {
	DualArray,
	DualMatrix,
	DualNumber
} = require('./Dual.js');
const {Matrix, Array2D} = require('./Matrix.js');

const logger = new Logger(path.basename(__filename));

describe('Matrix', function(){
	it('should support 2D indexing and mutation', function(){
		const A = Matrix(2, 3);
		assert.equal(A[0][0], 0);
		assert.equal(A[1][2], 0);

		A[0][1] = 5;
		A[1][0] = -3;
		assert.equal(A[0][1], 5);
		assert.equal(A[1][0], -3);
	});

	it('should add two matrices', function(){
		const A = Matrix(2, 2, new Float64Array([1, 2, 3, 4]));
		const B = Matrix(2, 2, new Float64Array([5, 6, 7, 8]));
		const C = A.add(B);

		assert.deepEqual(C.data, new Float64Array([6, 8, 10, 12]));
	});

	it('should throw on dimension mismatch for add (no broadcasting)', function(){
		const A = Matrix(2, 2, [1, 2, 3, 4]);
		const B = Matrix(2, 1, [10, 20]);
		assert.throws(() => A.add(B), /dimension mismatch/);
	});

	it('should perform matrix multiplication (matmul via mul)', function(){
		const A = Matrix(2, 3, new Float64Array([1, 2, 3, 4, 5, 6]));
		const B = Matrix(3, 2, new Float64Array([7, 8, 9, 10, 11, 12]));
		const C = A.mul(B);

		assert.deepEqual(C.data, new Float64Array([58, 64, 139, 154]));
	});

	it('should scale a matrix by a scalar', function(){
		const A = Matrix(2, 2, new Float64Array([1, 2, 3, 4]));
		const B = A.scalar(2);

		assert.deepEqual(B.data, new Float64Array([2, 4, 6, 8]));
	});

	it('should transpose a matrix', function(){
		const A = Matrix(2, 3, new Float64Array([1, 2, 3, 4, 5, 6]));
		const B = A.transpose();

		assert.deepEqual(B.data, new Float64Array([1, 4, 2, 5, 3, 6]));
		assert.deepEqual(B.dimensions, [3, 2]);
	});

	it('should create an identity matrix', function(){
		const I = Matrix.identity(3);

		const expected = new Float64Array([
			1, 0, 0,
			0, 1, 0,
			0, 0, 1
		]);
		assert.deepEqual(I.data, expected);
	});

	it('should compute the determinant', function(){
		const A = Matrix(2, 2, new Float64Array([1, 2, 3, 4]));
		assert.equal(A.determinant(), -2);

		const B = Matrix(3, 3, new Float64Array([6, 1, 1, 4, -2, 5, 2, 8, 7]));
		assert.equal(B.determinant(), -306);
	});

	it('should compute the inverse of a matrix', function(){
		// Test 2x2 matrix
		const A = Matrix(2, 2, new Float64Array([4, 7, 2, 6]));
		const AInv = A.inverse();
		const I2 = A.mul(AInv);

		// Check that A * A^-1 ≈ I (within floating point tolerance)
		assert.approximately(I2[0][0], 1, 1e-10);
		assert.approximately(I2[0][1], 0, 1e-10);
		assert.approximately(I2[1][0], 0, 1e-10);
		assert.approximately(I2[1][1], 1, 1e-10);

		// Test 3x3 matrix
		const B = Matrix(3, 3, new Float64Array([
			3, 0, 2,
			2, 0, -2,
			0, 1, 1
		]));
		const BInv = B.inverse();
		const I3 = B.mul(BInv);

		// Verify B * B^-1 ≈ I
		for(let i = 0; i < 3; ++i){
			for(let j = 0; j < 3; ++j){
				const expected = i === j ? 1 : 0;
				assert.approximately(I3[i][j], expected, 1e-10);
			}
		}

		// Test 1x1 matrix
		const C = Matrix(1, 1, new Float64Array([5]));
		const CInv = C.inverse();
		assert.approximately(CInv[0][0], 0.2, 1e-10);

		// Test that singular matrix throws error
		const singular = Matrix(2, 2, new Float64Array([1, 2, 2, 4]));
		assert.throws(() => singular.inverse(), /singular/);

		// Test that non-square matrix throws error
		const nonSquare = Matrix(2, 3);
		assert.throws(() => nonSquare.inverse(), /only defined for square/);
	});

	it('should provide a formatted string representation via toString', function(){
		const A = Matrix(3, 3, [1, 2, 3, 4, 5, 6, 7, 8, 9]);
		const strA = A.toString();
		logger.info(`Fancy 3x3 matrix:\n${strA}`);
		assert.ok(strA.includes('┌ 1.00  2.00  3.00 ┐'));
		assert.ok(strA.includes('│ 4.00  5.00  6.00 │'));
		assert.ok(strA.includes('└ 7.00  8.00  9.00 ┘'));

		const B = Matrix(1, 3, [1, 2, 3]);
		const strB = B.toString();
		logger.info(`Fancy 1x3 matrix:\n${strB}`);
		assert.equal(strB, '[ 1.00  2.00  3.00 ]');
	});

	it('should throw on dimension mismatch for add', function(){
		const A = Matrix(2, 2);
		const B = Matrix(3, 2);

		assert.throws(() => A.add(B), /dimension mismatch/);
	});

	it('should throw on dimension mismatch for mul (matmul)', function(){
		const A = Matrix(2, 2);
		const B = Matrix(3, 3);

		assert.throws(() => A.mul(B), /dimension mismatch/);
	});

	it('should handle 1x1 matrix arithmetic', function(){
		const A = Matrix(1, 1, [5]);
		const B = Matrix(1, 1, [10]);
		assert.equal(A.add(B)[0][0], 15);
		assert.equal(A.mul(B)[0][0], 50);
	});

	it('should return 0 for determinant of a singular matrix', function(){
		const A = Matrix(2, 2, [1, 2, 2, 4]);
		assert.equal(A.determinant(), 0);
	});

	it.skip('should measure large matrix multiplication time', function(){
		this.timeout(10e3);

		const size = 500;
		const A = Matrix(size, size, new Float64Array(size * size).fill(1));
		const B = Matrix(size, size, new Float64Array(size * size).fill(1));

		const start = performance.now();
		const C = A.multiply(B);
		const end = performance.now();

		const elapsedMs = end - start;
		logger.info(`Multiplying two ${size}x${size} matrices took ${elapsedMs.toFixed(2)} ms`);

		assert.equal(C.dimensions[0], size);
		assert.equal(C.dimensions[1], size);
		assert.equal(C[0][0], size);
	});
});

describe('Array2D', function(){
	it('should support 2D indexing and mutation', function(){
		const A = Array2D(2, 3);
		assert.equal(A[0][0], 0);
		assert.equal(A[1][2], 0);

		A[0][1] = 5;
		A[1][0] = -3;
		assert.equal(A[0][1], 5);
		assert.equal(A[1][0], -3);
	});

	it('should support broadcasting in addition', function(){
		const A = Array2D(2, 3, [1, 2, 3, 4, 5, 6]);

		// Column vector broadcasting (2x1)
		const col = Array2D(2, 1, [10, 20]);
		const B = A.add(col);
		assert.deepEqual(B.data, new Float64Array([11, 12, 13, 24, 25, 26]));

		// Row vector broadcasting (1x3)
		const row = Array2D(1, 3, [100, 200, 300]);
		const C = A.add(row);
		assert.deepEqual(C.data, new Float64Array([101, 202, 303, 104, 205, 306]));
	});

	it('should support broadcasting in subtraction', function(){
		const A = Array2D(2, 2, [10, 20, 30, 40]);
		const col = Array2D(2, 1, [1, 2]);
		const B = A.sub(col);
		assert.deepEqual(B.data, new Float64Array([9, 19, 28, 38]));
	});

	it('should support broadcasting in min and max', function(){
		const A = Array2D(2, 2, [10, 5, 2, 20]);
		const threshold = Array2D(2, 1, [8, 15]);

		const high = A.max(threshold);
		assert.deepEqual(high.data, new Float64Array([10, 8, 15, 20]));

		const low = A.min(threshold);
		assert.deepEqual(low.data, new Float64Array([8, 5, 2, 15]));
	});

	it('should perform matrix multiplication on arrays (matmul via mul)', function(){
		const A = Array2D(2, 3, new Float64Array([1, 2, 3, 4, 5, 6]));
		const B = Array2D(3, 2, new Float64Array([7, 8, 9, 10, 11, 12]));
		const C = A.mul(B);

		assert.deepEqual(C.data, new Float64Array([58, 64, 139, 154]));
	});

	it('should support broadcasting in element-wise multiplication (via multiply)', function(){
		const A = Array2D(2, 3, [1, 2, 3, 4, 5, 6]);
		const col = Array2D(2, 1, [2, 10]);
		const B = A.multiply(col);
		assert.deepEqual(B.data, new Float64Array([2, 4, 6, 40, 50, 60]));
	});

	it('should scale an array by a scalar', function(){
		const A = Array2D(2, 2, new Float64Array([1, 2, 3, 4]));
		const B = A.scalar(2);

		assert.deepEqual(B.data, new Float64Array([2, 4, 6, 8]));
	});

	it('should transpose an array', function(){
		const A = Array2D(2, 3, new Float64Array([1, 2, 3, 4, 5, 6]));
		const B = A.transpose();

		assert.deepEqual(B.data, new Float64Array([1, 4, 2, 5, 3, 6]));
		assert.deepEqual(B.dimensions, [3, 2]);
	});

	it('should support sum reduction', function(){
		const A = Array2D(2, 3, [1, 2, 3, 4, 5, 6]);

		// Column sum (axis 0) -> 1x3 result
		const colSum = A.sum(0);
		assert.deepEqual(colSum.data, new Float64Array([5, 7, 9]));

		// Row sum (axis 1) -> 2x1 result
		const rowSum = A.sum(1);
		assert.deepEqual(rowSum.data, new Float64Array([6, 15]));

		// Global sum -> 1x1 result
		const totalSum = A.sum();
		assert.deepEqual(totalSum.data, new Float64Array([21]));
	});

	it('should provide a formatted string representation via toString', function(){
		const A = Array2D(3, 3, [1, 2, 3, 4, 5, 6, 7, 8, 9]);
		const strA = A.toString();
		assert.ok(strA.includes('┌ 1.00  2.00  3.00 ┐'));
		assert.ok(strA.includes('│ 4.00  5.00  6.00 │'));
		assert.ok(strA.includes('└ 7.00  8.00  9.00 ┘'));
	});

	it('should throw on dimension mismatch for add (no valid broadcast)', function(){
		const A = Array2D(2, 2);
		const B = Array2D(3, 2);

		assert.throws(() => A.add(B), /dimension mismatch/);
	});

	it('should throw on dimension mismatch for multiply', function(){
		const A = Array2D(2, 2);
		const B = Array2D(3, 3);

		assert.throws(() => A.multiply(B), /dimension mismatch/);
	});

	it('should handle 1x1 array arithmetic', function(){
		const A = Array2D(1, 1, [5]);
		const B = Array2D(1, 1, [10]);
		assert.equal(A.add(B)[0][0], 15);
		assert.equal(A.multiply(B)[0][0], 50);
	});
});

const testScale = 100;
describe('DualNumber', function(){
	it('should perform addition correctly', function(){
		for(let a = -testScale; a <= testScale; ++a){
			for(let b = -testScale; b <= testScale; b += 10){
				const dn1 = DualNumber(a, 1);
				const dn2 = DualNumber(b, 0);
				const dn3 = dn1.add(dn2);
				const dn4 = Math.ceil(Math.random() * testScale);

				assert.equal(dn3.real, a + b);
				assert.equal(dn3.dual, 1);
				assert.equal(dn1.add(dn2).add(dn4).real, a + b + dn4);
			}
		}
	});

	it('should perform subtraction correctly', function(){
		for(let a = -testScale; a <= testScale; ++a){
			for(let b = -testScale; b <= testScale; b += 10){
				const dn1 = DualNumber(a, 1);
				const dn2 = DualNumber(b, 0);
				const dn3 = dn1.sub(dn2);
				const dn4 = Math.ceil(Math.random() * testScale);

				assert.equal(dn3.real, a - b);
				assert.equal(dn3.dual, 1);
				assert.equal(dn1.sub(dn2).sub(dn4).real, a - b - dn4);
			}
		}
	});

	it('should perform multiplication correctly', function(){
		for(let a = -testScale; a <= testScale; a += 5){
			for(let b = -testScale; b <= testScale; b += 10){
				const dn1 = DualNumber(a, 1);
				const dn2 = DualNumber(b, 0);
				const dn3 = dn1.mul(dn2);
				const dn4 = Math.ceil(Math.random() * testScale);

				assert.equal(dn3.real, a * b);
				assert.equal(dn3.dual, b);
				assert.equal(dn1.mul(dn2).mul(dn4).real, a * b * dn4);
			}
		}
	});

	it('should perform division correctly', function(){
		for(let a = -testScale; a <= testScale; a += 5){
			for(let b = -testScale; b <= testScale; b += 10){
				if(b === 0) continue;
				const dn1 = DualNumber(a, 1);
				const dn2 = DualNumber(b, 0);
				const dn3 = dn1.div(dn2);
				const dn4 = Math.ceil(Math.random() * testScale);

				assert.equal(dn3.real, a / b);
				assert.equal(dn3.dual, 1 / b);
				assert.equal(dn1.div(dn2).div(dn4).real, (a / b) / dn4);
			}
		}
	});

	it('should compute derivatives via dual part', function(){
		for(let x = -testScale; x <= testScale; x += 5){
			const dn = DualNumber(x, 1);

			// f(x) = x^2
			const f1 = dn.mul(dn);
			assert.equal(f1.real, x * x);
			assert.equal(f1.dual, 2 * x);

			// f(x) = x^3 + 2x + 1
			const f2 = dn.mul(dn).mul(dn).add(dn.mul(2)).add(1);
			assert.equal(f2.real, x * x * x + 2 * x + 1);
			assert.equal(f2.dual, 3 * x * x + 2);
		}
	});

	it('should compute gradients via backward propagation', function(){
		for(let x = -testScale; x <= testScale; x += 5){
			const dn = DualNumber(x, 0);

			// f(x) = x^2
			const f = dn.mul(dn);

			f.backprop();

			assert.equal(f.real, x * x);
			assert.equal(dn.grad, 2 * x);
		}
	});

	it('should handle the "Diamond Problem" (reusing a variable in the graph)', function(){
		const x = DualNumber(1);
		const a = x.mul(2);
		const b = x.mul(3);
		const y = a.add(b); // y = 2x + 3x = 5x

		y.backprop();

		assert.equal(x.grad, 5);
	});
});

describe('DualMatrix', function(){
	it('should perform matrix addition correctly (forward and backward)', function(){
		const A = DualMatrix(2, 2, new Float64Array([1, 2, 3, 4]));
		const B = DualMatrix(2, 2, new Float64Array([5, 6, 7, 8]));
		const C = A.add(B);

		assert.deepEqual(C.real.data, new Float64Array([6, 8, 10, 12]));

		C.backprop();

		assert.deepEqual(A.grad.data, new Float64Array([1, 1, 1, 1]));
		assert.deepEqual(B.grad.data, new Float64Array([1, 1, 1, 1]));
	});

	it('should perform matrix multiplication correctly via mul (forward and backward)', function(){
		// A (2x2) * B (2x1) = C (2x1)
		// [1 2]   [5]   [1*5 + 2*6]   [17]
		// [3 4] * [6] = [3*5 + 4*6] = [39]
		const A = DualMatrix(2, 2, new Float64Array([1, 2, 3, 4]));
		const B = DualMatrix(2, 1, new Float64Array([5, 6]));
		const C = A.mul(B);

		assert.deepEqual(C.real.data, new Float64Array([17, 39]));

		// Backprop
		// gradA = gradC * B^T = [1] * [5 6] = [5 6]
		//                       [1]           [5 6]
		// gradB = A^T * gradC = [1 3] * [1] = [4]
		//                       [2 4]   [1]   [6]
		C.backprop();

		assert.deepEqual(A.grad.data, new Float64Array([5, 6, 5, 6]));
		assert.deepEqual(B.grad.data, new Float64Array([4, 6]));
	});

	it('should handle reused matrices in a graph (Diamond Problem)', function(){
		const A = DualMatrix(2, 2, new Float64Array([1, 2, 3, 4]));
		const B = A.add(A);

		B.backprop();

		assert.deepEqual(A.grad.data, new Float64Array([2, 2, 2, 2]));
	});

	it('should support element-wise map (e.g., for activations)', function(){
		const A = DualMatrix(1, 2, new Float64Array([1, -2]));
		const B = A.map(x => x.real > 0 ? x : DualNumber(0));

		assert.deepEqual(B.real.data, new Float64Array([1, 0]));

		B.backprop();

		assert.deepEqual(A.grad.data, new Float64Array([1, 0]));
	});

	it('should provide a string representation via toString', function(){
		const A = DualMatrix(1, 1, [5]);
		const str = A.toString();
		logger.info(`DualMatrix string representation: ${str}`);
		assert.ok(str.includes('DualMatrix(1x1)'));
		assert.ok(str.includes('Real:'));
		assert.ok(str.includes('5'));
	});

	it('should correctly reset gradients in a mixed graph (Matrix + Scalar)', function(){
		const A = DualMatrix(1, 2, [1, 2]);
		const B = DualMatrix(2, 1, [3, 4]);
		const C = A.mul(B);

		const scalarOut = C[0][0].add(10);

		scalarOut.backprop();

		assert.notEqual(A.grad.data[0], 0);
		assert.notEqual(scalarOut.grad, 0);

		scalarOut.zeroGrads();

		assert.equal(A.grad.data[0], 0);
		assert.equal(A.grad.data[1], 0);
		assert.equal(scalarOut.grad, 0);
	});

	it('should propagate dual property (Forward-Mode AD) through DualMatrix', function(){
		const A = DualMatrix(2, 2, [1, 2, 3, 4], [1, 0, 0, 1]);
		const B = DualMatrix(2, 2, [5, 6, 7, 8], [0, 1, 1, 0]);
		const C = A.add(B);
		assert.deepEqual(C.dual.data, new Float64Array([1, 1, 1, 1]));
		const D = A.mul(B);
		assert.deepEqual(D.dual.data, new Float64Array([7, 7, 11, 11]));
	});
});

describe('DualArray', function(){
	it('should support broadcasting in addition (forward and backward)', function(){
		const A = DualArray(2, 3, [1, 2, 3, 4, 5, 6]);
		const col = DualArray(2, 1, [10, 20]);

		const sum = A.add(col);
		assert.deepEqual(sum.real.data, new Float64Array([11, 12, 13, 24, 25, 26]));

		sum.backprop();

		// Gradient for A should be all ones
		assert.deepEqual(A.grad.data, new Float64Array([1, 1, 1, 1, 1, 1]));

		// Gradient for col (2x1) should be the sum of gradients across each row of the output
		assert.deepEqual(col.grad.data, new Float64Array([3, 3]));
	});

	it('should support broadcasting in subtraction (forward and backward)', function(){
		const A = DualArray(2, 2, [10, 20, 30, 40]);
		const col = DualArray(2, 1, [1, 2]);

		const diff = A.sub(col);
		assert.deepEqual(diff.real.data, new Float64Array([9, 19, 28, 38]));

		diff.backprop();

		// Gradient for A should be all ones
		assert.deepEqual(A.grad.data, new Float64Array([1, 1, 1, 1]));

		// Gradient for col (2x1) should be -sum of gradients across each row
		assert.deepEqual(col.grad.data, new Float64Array([-2, -2]));
	});

	it('should support broadcasting in min and max (forward and backward)', function(){
		const A = DualArray(2, 2, [10, 5, 2, 20]);
		const threshold = DualArray(2, 1, [8, 15]);

		// Max test
		const high = A.max(threshold);
		assert.deepEqual(high.real.data, new Float64Array([10, 8, 15, 20]));

		high.backprop();
		// Indices where A > threshold: [0, 0] (10 > 8), [1, 1] (20 > 15)
		// Indices where threshold > A: [0, 1] (8 > 5), [1, 0] (15 > 2)
		assert.deepEqual(A.grad.data, new Float64Array([1, 0, 0, 1]));
		assert.deepEqual(threshold.grad.data, new Float64Array([1, 1]));

		A.zeroGrads();
		threshold.zeroGrads();

		// Min test
		const low = A.min(threshold);
		assert.deepEqual(low.real.data, new Float64Array([8, 5, 2, 15]));

		low.backprop();
		// Indices where A < threshold: [0, 1] (5 < 8), [1, 0] (2 < 15)
		// Indices where threshold < A: [0, 0] (8 < 10), [1, 1] (15 < 20)
		assert.deepEqual(A.grad.data, new Float64Array([0, 1, 1, 0]));
		assert.deepEqual(threshold.grad.data, new Float64Array([1, 1]));
	});

	it('should handle ties in min and max by splitting gradients', function(){
		const A = DualArray(1, 2, [10, 10]);
		const B = DualArray(1, 2, [10, 5]);

		const res = A.max(B);
		res.backprop();

		// At index 0, A[0]==B[0]==10, so gradient should be 0.5 each
		assert.equal(A.grad.data[0], 0.5);
		assert.equal(B.grad.data[0], 0.5);

		// At index 1, A[1]==10 > B[1]==5, so A gets full gradient
		assert.equal(A.grad.data[1], 1.0);
		assert.equal(B.grad.data[1], 0.0);
	});

	it('should support sum reduction (forward and backward)', function(){
		const A = DualArray(2, 3, [1, 2, 3, 4, 5, 6]);

		// Row sum (axis 1) -> 2x1 result
		const rowSum = A.sum(1);
		assert.deepEqual(rowSum.real.data, new Float64Array([6, 15]));

		rowSum.backprop();
		assert.deepEqual(A.grad.data, new Float64Array([1, 1, 1, 1, 1, 1]));
	});

	it('should support broadcasting in element-wise multiplication (forward and backward)', function(){
		const A = DualArray(2, 3, [1, 2, 3, 4, 5, 6]);
		const col = DualArray(2, 1, [2, 10]);

		const prod = A.multiply(col);
		assert.deepEqual(prod.real.data, new Float64Array([2, 4, 6, 40, 50, 60]));

		prod.backprop();

		// dL/dA_ij = 1 * col_i
		assert.deepEqual(A.grad.data, new Float64Array([2, 2, 2, 10, 10, 10]));

		// dL/dcol_i = sum_j (1 * A_ij)
		// col_0: 1 + 2 + 3 = 6
		// col_1: 4 + 5 + 6 = 15
		assert.deepEqual(col.grad.data, new Float64Array([6, 15]));
	});

	it('should provide a string representation via toString', function(){
		const A = DualArray(1, 1, [5]);
		const str = A.toString();
		assert.ok(str.includes('DualArray(1x1)'));
		assert.ok(str.includes('Real:'));
		assert.ok(str.includes('5'));
	});
});

