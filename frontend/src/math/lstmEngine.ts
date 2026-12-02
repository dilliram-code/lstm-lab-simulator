/**
 * Pure, UI-independent Mathematical Engine for LSTM Virtual Lab.
 *
 * Implements exact floating-point vector/matrix operations, activation
 * functions, single-step & multi-step LSTM/RNN/GRU forward propagation,
 * exact Backpropagation Through Time (BPTT), and numerical gradient checking.
 *
 * Canonical Equation Convention (Part 20.2):
 *   z_t     = [h_(t-1); x_t]
 *   f_t     = sigmoid(W_f * z_t + b_f)
 *   i_t     = sigmoid(W_i * z_t + b_i)
 *   C_tilde = tanh(W_C * z_t + b_C)
 *   C_t     = f_t (*) C_(t-1) + i_t (*) C_tilde
 *   o_t     = sigmoid(W_o * z_t + b_o)
 *   h_t     = o_t (*) tanh(C_t)
 */

export type Vector = number[];
export type Matrix = number[][]; // [rows][cols]

export interface GateParams {
  W: Matrix; // shape [hiddenSize, hiddenSize + inputSize]
  b: Vector; // shape [hiddenSize]
}

export interface LSTMWeights {
  inputSize: number;
  hiddenSize: number;
  forget: GateParams;    // W_f, b_f
  input: GateParams;     // W_i, b_i
  candidate: GateParams; // W_C, b_C
  output: GateParams;    // W_o, b_o
}

export interface ReadoutWeights {
  W_y: Matrix; // shape [outputSize, hiddenSize]
  b_y: Vector; // shape [outputSize]
}

export interface LSTMStepInput {
  x_t: Vector;
  h_prev: Vector;
  C_prev: Vector;
  weights: LSTMWeights;
}

export interface LSTMStepTrace {
  inputSize: number;
  hiddenSize: number;
  x_t: Vector;
  h_prev: Vector;
  C_prev: Vector;
  z_t: Vector;            // [h_prev; x_t]
  a_f: Vector;            // W_f z_t + b_f
  f_t: Vector;            // sigmoid(a_f)
  a_i: Vector;            // W_i z_t + b_i
  i_t: Vector;            // sigmoid(a_i)
  a_C: Vector;            // W_C z_t + b_C
  C_tilde: Vector;        // tanh(a_C)
  retainedMemory: Vector; // f_t (*) C_prev
  addedMemory: Vector;    // i_t (*) C_tilde
  C_t: Vector;            // retainedMemory + addedMemory
  a_o: Vector;            // W_o z_t + b_o
  o_t: Vector;            // sigmoid(a_o)
  tanhC: Vector;          // tanh(C_t)
  h_t: Vector;            // o_t (*) tanhC
}

export interface RNNWeights {
  inputSize: number;
  hiddenSize: number;
  outputSize: number;
  W_hh: Matrix; // [hiddenSize, hiddenSize]
  W_xh: Matrix; // [hiddenSize, inputSize]
  b_h: Vector;  // [hiddenSize]
  W_hy: Matrix; // [outputSize, hiddenSize]
  b_y: Vector;  // [outputSize]
}

export interface RNNStepTrace {
  t: number;
  x_t: Vector;
  h_prev: Vector;
  a_h: Vector;
  h_t: Vector;
  y_t: Vector;
}

export interface GRUWeights {
  inputSize: number;
  hiddenSize: number;
  W_z: Matrix; b_z: Vector;
  W_r: Matrix; b_r: Vector;
  W_h: Matrix; b_h: Vector;
}

export interface GRUStepTrace {
  t: number;
  x_t: Vector;
  h_prev: Vector;
  z_t: Vector;
  r_t: Vector;
  h_tilde: Vector;
  h_t: Vector;
}

export interface BPTTTimeStepDetail {
  t: number;
  forward: LSTMStepTrace;
  y_hat: Vector;
  y_target: Vector;
  loss_t: number;
  dL_dy_hat: Vector;
  dL_dh_t: Vector;       // total gradient arriving at h_t (readout + future)
  dL_dC_t: Vector;       // total gradient arriving at C_t
  dL_do_t: Vector;
  dL_da_o: Vector;
  dL_df_t: Vector;
  dL_da_f: Vector;
  dL_di_t: Vector;
  dL_da_i: Vector;
  dL_dC_tilde: Vector;
  dL_da_C: Vector;
  dL_dh_prev: Vector;
  dL_dC_prev: Vector;
  cellCarryNorm: number; // ||dC_T / dC_t|| approx product of forget gates
}

export interface BPTTResult {
  steps: BPTTTimeStepDetail[];
  totalLoss: number;
  gradNormBeforeClip: number;
  gradNormAfterClip: number;
  clipped: boolean;
  grads: {
    dW_f: Matrix; db_f: Vector;
    dW_i: Matrix; db_i: Vector;
    dW_C: Matrix; db_C: Vector;
    dW_o: Matrix; db_o: Vector;
    dW_y: Matrix; db_y: Vector;
  };
  updatedWeightsPreview: {
    weights: LSTMWeights;
    readout: ReadoutWeights;
  };
}

// ============================================================================
// Scalar Activation Functions & Derivatives
// ============================================================================

export function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

export function sigmoidDerivative(z: number): number {
  const s = sigmoid(z);
  return s * (1 - s);
}

export function tanhAct(z: number): number {
  return Math.tanh(z);
}

export function tanhDerivative(z: number): number {
  const t = Math.tanh(z);
  return 1 - t * t;
}

export function relu(z: number): number {
  return z > 0 ? z : 0;
}

export function reluDerivative(z: number): number {
  return z > 0 ? 1 : 0;
}

// ============================================================================
// Vector & Matrix Validation and Primitives
// ============================================================================

export function assertFiniteVector(v: Vector, name: string): void {
  if (!Array.isArray(v) || v.length === 0) {
    throw new Error(`${name} must be a non-empty vector.`);
  }
  for (let i = 0; i < v.length; i++) {
    if (!Number.isFinite(v[i])) {
      throw new Error(`${name}[${i}] is not a finite number.`);
    }
  }
}

export function assertMatrixShape(
  M: Matrix,
  expectedRows: number,
  expectedCols: number,
  name: string
): void {
  if (!Array.isArray(M) || M.length !== expectedRows) {
    throw new Error(
      `${name} row count mismatch: expected ${expectedRows}, got ${Array.isArray(M) ? M.length : 'non-array'}.`
    );
  }
  for (let r = 0; r < M.length; r++) {
    if (!Array.isArray(M[r]) || M[r].length !== expectedCols) {
      throw new Error(
        `${name}[${r}] column count mismatch: expected ${expectedCols}, got ${
          Array.isArray(M[r]) ? M[r].length : 'non-array'
        }.`
      );
    }
    for (let c = 0; c < M[r].length; c++) {
      if (!Number.isFinite(M[r][c])) {
        throw new Error(`${name}[${r}][${c}] is not a finite number.`);
      }
    }
  }
}

export function zeros(n: number): Vector {
  return new Array(n).fill(0);
}

export function zeroMatrix(rows: number, cols: number): Matrix {
  return Array.from({ length: rows }, () => new Array(cols).fill(0));
}

export function cloneMatrix(M: Matrix): Matrix {
  return M.map((row) => [...row]);
}

export function dot(a: Vector, b: Vector): number {
  if (a.length !== b.length) {
    throw new Error(`Dot product dimension mismatch: ${a.length} vs ${b.length}.`);
  }
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

export function vecAdd(a: Vector, b: Vector): Vector {
  if (a.length !== b.length) {
    throw new Error(`Vector addition dimension mismatch: ${a.length} vs ${b.length}.`);
  }
  return a.map((val, i) => val + b[i]);
}

export function vecSub(a: Vector, b: Vector): Vector {
  if (a.length !== b.length) {
    throw new Error(`Vector subtraction dimension mismatch: ${a.length} vs ${b.length}.`);
  }
  return a.map((val, i) => val - b[i]);
}

export function hadamard(a: Vector, b: Vector): Vector {
  if (a.length !== b.length) {
    throw new Error(`Hadamard product dimension mismatch: ${a.length} vs ${b.length}.`);
  }
  return a.map((val, i) => val * b[i]);
}

export function vecScale(a: Vector, s: number): Vector {
  return a.map((val) => val * s);
}

export function l2Norm(v: Vector): number {
  let sum = 0;
  for (let i = 0; i < v.length; i++) sum += v[i] * v[i];
  return Math.sqrt(sum);
}

export function matVecMul(M: Matrix, v: Vector): Vector {
  if (M.length === 0) throw new Error('Matrix cannot be empty.');
  const cols = M[0].length;
  if (cols !== v.length) {
    throw new Error(
      `Matrix-vector multiplication mismatch: matrix has ${cols} columns, vector has ${v.length} elements.`
    );
  }
  return M.map((row, r) => {
    if (row.length !== cols) {
      throw new Error(`Ragged matrix at row ${r}: expected ${cols} columns, got ${row.length}.`);
    }
    return dot(row, v);
  });
}

export function matMul(A: Matrix, B: Matrix): Matrix {
  if (A.length === 0 || B.length === 0) {
    throw new Error('Matrices cannot be empty.');
  }
  const aRows = A.length;
  const aCols = A[0].length;
  const bRows = B.length;
  const bCols = B[0].length;
  assertMatrixShape(A, aRows, aCols, 'Matrix A');
  assertMatrixShape(B, bRows, bCols, 'Matrix B');
  if (aCols !== bRows) {
    throw new Error(
      `Matrix multiplication dimension mismatch: A is (${aRows}×${aCols}) and B is (${bRows}×${bCols}). Inner dimensions ${aCols} and ${bRows} must match.`
    );
  }
  const out = zeroMatrix(aRows, bCols);
  for (let i = 0; i < aRows; i++) {
    for (let k = 0; k < aCols; k++) {
      const aik = A[i][k];
      for (let j = 0; j < bCols; j++) {
        out[i][j] += aik * B[k][j];
      }
    }
  }
  return out;
}

export function matTranspose(A: Matrix): Matrix {
  if (A.length === 0) return [];
  const rows = A.length;
  const cols = A[0].length;
  const out = zeroMatrix(cols, rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      out[c][r] = A[r][c];
    }
  }
  return out;
}

export function outerProduct(a: Vector, b: Vector): Matrix {
  return a.map((ai) => b.map((bj) => ai * bj));
}

export function matAddInPlace(target: Matrix, delta: Matrix): void {
  for (let r = 0; r < target.length; r++) {
    for (let c = 0; c < target[r].length; c++) {
      target[r][c] += delta[r][c];
    }
  }
}

export function vecAddInPlace(target: Vector, delta: Vector): void {
  for (let i = 0; i < target.length; i++) {
    target[i] += delta[i];
  }
}

// ============================================================================
// Single-Step LSTM Forward Calculation
// ============================================================================

export function validateLSTMInputs(input: LSTMStepInput): void {
  const { x_t, h_prev, C_prev, weights } = input;
  const { inputSize, hiddenSize } = weights;
  if (inputSize < 1 || hiddenSize < 1) {
    throw new Error('inputSize and hiddenSize must be >= 1.');
  }
  assertFiniteVector(x_t, 'x_t');
  assertFiniteVector(h_prev, 'h_(t-1)');
  assertFiniteVector(C_prev, 'C_(t-1)');

  if (x_t.length !== inputSize) {
    throw new Error(`x_t length (${x_t.length}) does not match inputSize (${inputSize}).`);
  }
  if (h_prev.length !== hiddenSize) {
    throw new Error(`h_(t-1) length (${h_prev.length}) does not match hiddenSize (${hiddenSize}).`);
  }
  if (C_prev.length !== hiddenSize) {
    throw new Error(`C_(t-1) length (${C_prev.length}) does not match hiddenSize (${hiddenSize}).`);
  }

  const zDim = hiddenSize + inputSize;
  const gates: Array<[string, GateParams]> = [
    ['forget', weights.forget],
    ['input', weights.input],
    ['candidate', weights.candidate],
    ['output', weights.output],
  ];
  for (const [name, g] of gates) {
    assertMatrixShape(g.W, hiddenSize, zDim, `W_${name}`);
    assertFiniteVector(g.b, `b_${name}`);
    if (g.b.length !== hiddenSize) {
      throw new Error(`b_${name} length (${g.b.length}) does not match hiddenSize (${hiddenSize}).`);
    }
  }
}

export function lstmStep(input: LSTMStepInput): LSTMStepTrace {
  validateLSTMInputs(input);
  const { x_t, h_prev, C_prev, weights } = input;
  const z_t = [...h_prev, ...x_t];

  const a_f = vecAdd(matVecMul(weights.forget.W, z_t), weights.forget.b);
  const f_t = a_f.map(sigmoid);

  const a_i = vecAdd(matVecMul(weights.input.W, z_t), weights.input.b);
  const i_t = a_i.map(sigmoid);

  const a_C = vecAdd(matVecMul(weights.candidate.W, z_t), weights.candidate.b);
  const C_tilde = a_C.map(tanhAct);

  const retainedMemory = hadamard(f_t, C_prev);
  const addedMemory = hadamard(i_t, C_tilde);
  const C_t = vecAdd(retainedMemory, addedMemory);

  const a_o = vecAdd(matVecMul(weights.output.W, z_t), weights.output.b);
  const o_t = a_o.map(sigmoid);

  const tanhC = C_t.map(tanhAct);
  const h_t = hadamard(o_t, tanhC);

  return {
    inputSize: weights.inputSize,
    hiddenSize: weights.hiddenSize,
    x_t: [...x_t],
    h_prev: [...h_prev],
    C_prev: [...C_prev],
    z_t,
    a_f,
    f_t,
    a_i,
    i_t,
    a_C,
    C_tilde,
    retainedMemory,
    addedMemory,
    C_t,
    a_o,
    o_t,
    tanhC,
    h_t,
  };
}

// ============================================================================
// Multi-Step LSTM Forward Propagation
// ============================================================================

export function lstmForwardSequence(
  sequence: Vector[],
  weights: LSTMWeights,
  initialH?: Vector,
  initialC?: Vector
): LSTMStepTrace[] {
  if (sequence.length === 0) {
    throw new Error('Input sequence must have at least one time step.');
  }
  let h_prev = initialH ? [...initialH] : zeros(weights.hiddenSize);
  let C_prev = initialC ? [...initialC] : zeros(weights.hiddenSize);
  const traces: LSTMStepTrace[] = [];

  for (let t = 0; t < sequence.length; t++) {
    const trace = lstmStep({
      x_t: sequence[t],
      h_prev,
      C_prev,
      weights,
    });
    traces.push(trace);
    h_prev = trace.h_t;
    C_prev = trace.C_t;
  }
  return traces;
}

// ============================================================================
// Simple RNN & GRU Forward Propagation (for Comparisons & Labs)
// ============================================================================

export function rnnForwardSequence(
  sequence: Vector[],
  weights: RNNWeights,
  initialH?: Vector
): RNNStepTrace[] {
  let h_prev = initialH ? [...initialH] : zeros(weights.hiddenSize);
  const traces: RNNStepTrace[] = [];

  for (let t = 0; t < sequence.length; t++) {
    const x_t = sequence[t];
    const hh = matVecMul(weights.W_hh, h_prev);
    const xh = matVecMul(weights.W_xh, x_t);
    const a_h = vecAdd(vecAdd(hh, xh), weights.b_h);
    const h_t = a_h.map(tanhAct);
    const y_t = vecAdd(matVecMul(weights.W_hy, h_t), weights.b_y);
    traces.push({
      t: t + 1,
      x_t: [...x_t],
      h_prev: [...h_prev],
      a_h,
      h_t,
      y_t,
    });
    h_prev = h_t;
  }
  return traces;
}

export function gruForwardSequence(
  sequence: Vector[],
  weights: GRUWeights,
  initialH?: Vector
): GRUStepTrace[] {
  let h_prev = initialH ? [...initialH] : zeros(weights.hiddenSize);
  const traces: GRUStepTrace[] = [];

  for (let t = 0; t < sequence.length; t++) {
    const x_t = sequence[t];
    const cat = [...h_prev, ...x_t];
    const z_t = vecAdd(matVecMul(weights.W_z, cat), weights.b_z).map(sigmoid);
    const r_t = vecAdd(matVecMul(weights.W_r, cat), weights.b_r).map(sigmoid);
    const catReset = [...hadamard(r_t, h_prev), ...x_t];
    const h_tilde = vecAdd(matVecMul(weights.W_h, catReset), weights.b_h).map(tanhAct);
    const oneMinusZ = z_t.map((v) => 1 - v);
    const h_t = vecAdd(hadamard(oneMinusZ, h_prev), hadamard(z_t, h_tilde));
    traces.push({
      t: t + 1,
      x_t: [...x_t],
      h_prev: [...h_prev],
      z_t,
      r_t,
      h_tilde,
      h_t,
    });
    h_prev = h_t;
  }
  return traces;
}

// ============================================================================
// Exact Backpropagation Through Time (BPTT) for LSTM
// ============================================================================

export function lstmBPTT(
  sequence: Vector[],
  targets: Vector[],
  weights: LSTMWeights,
  readout: ReadoutWeights,
  options: {
    learningRate?: number;
    clipNorm?: number;
    initialH?: Vector;
    initialC?: Vector;
  } = {}
): BPTTResult {
  const { learningRate = 0.05, clipNorm = 5.0, initialH, initialC } = options;
  if (sequence.length !== targets.length) {
    throw new Error(`Sequence length (${sequence.length}) must match targets length (${targets.length}).`);
  }

  const T = sequence.length;
  const H = weights.hiddenSize;
  const Z = weights.hiddenSize + weights.inputSize;
  const O = readout.b_y.length;

  const forwardTraces = lstmForwardSequence(sequence, weights, initialH, initialC);
  const y_hats = forwardTraces.map((tr) => vecAdd(matVecMul(readout.W_y, tr.h_t), readout.b_y));

  // Accumulators
  const dW_f = zeroMatrix(H, Z);
  const db_f = zeros(H);
  const dW_i = zeroMatrix(H, Z);
  const db_i = zeros(H);
  const dW_C = zeroMatrix(H, Z);
  const db_C = zeros(H);
  const dW_o = zeroMatrix(H, Z);
  const db_o = zeros(H);
  const dW_y = zeroMatrix(O, H);
  const db_y = zeros(O);

  const W_f_T = matTranspose(weights.forget.W);
  const W_i_T = matTranspose(weights.input.W);
  const W_C_T = matTranspose(weights.candidate.W);
  const W_o_T = matTranspose(weights.output.W);
  const W_y_T = matTranspose(readout.W_y);

  let dh_next = zeros(H);
  let dC_next = zeros(H);
  let totalLoss = 0;

  // Track cumulative cell-state carry factor back from T
  let cumulativeForget = new Array(H).fill(1);
  const details: BPTTTimeStepDetail[] = new Array(T);

  for (let t = T - 1; t >= 0; t--) {
    const tr = forwardTraces[t];
    const y_hat = y_hats[t];
    const y_target = targets[t];
    const err = vecSub(y_hat, y_target);
    const loss_t = 0.5 * dot(err, err);
    totalLoss += loss_t;

    // Readout gradients
    const dL_dy_hat = err;
    matAddInPlace(dW_y, outerProduct(dL_dy_hat, tr.h_t));
    vecAddInPlace(db_y, dL_dy_hat);

    const dh_from_y = matVecMul(W_y_T, dL_dy_hat);
    const dL_dh_t = vecAdd(dh_from_y, dh_next);

    // Output gate: h_t = o_t (*) tanh(C_t)
    const dL_do_t = hadamard(dL_dh_t, tr.tanhC);
    const dL_da_o = hadamard(
      dL_do_t,
      tr.o_t.map((o) => o * (1 - o))
    );

    // Cell state: C_t receives gradient from h_t via tanh(C_t) AND from future C_(t+1) via f_(t+1)
    const dC_from_h = hadamard(
      hadamard(dL_dh_t, tr.o_t),
      tr.tanhC.map((tc) => 1 - tc * tc)
    );
    const dL_dC_t = vecAdd(dC_from_h, dC_next);

    // Forget gate: C_t = f_t (*) C_prev + i_t (*) C_tilde
    const dL_df_t = hadamard(dL_dC_t, tr.C_prev);
    const dL_da_f = hadamard(
      dL_df_t,
      tr.f_t.map((f) => f * (1 - f))
    );

    // Input gate
    const dL_di_t = hadamard(dL_dC_t, tr.C_tilde);
    const dL_da_i = hadamard(
      dL_di_t,
      tr.i_t.map((i) => i * (1 - i))
    );

    // Candidate memory
    const dL_dC_tilde = hadamard(dL_dC_t, tr.i_t);
    const dL_da_C = hadamard(
      dL_dC_tilde,
      tr.C_tilde.map((ct) => 1 - ct * ct)
    );

    // Parameter gradient accumulation
    matAddInPlace(dW_f, outerProduct(dL_da_f, tr.z_t));
    vecAddInPlace(db_f, dL_da_f);
    matAddInPlace(dW_i, outerProduct(dL_da_i, tr.z_t));
    vecAddInPlace(db_i, dL_da_i);
    matAddInPlace(dW_C, outerProduct(dL_da_C, tr.z_t));
    vecAddInPlace(db_C, dL_da_C);
    matAddInPlace(dW_o, outerProduct(dL_da_o, tr.z_t));
    vecAddInPlace(db_o, dL_da_o);

    // Gradient wrt concatenated z_t = [h_prev; x_t]
    const dz_f = matVecMul(W_f_T, dL_da_f);
    const dz_i = matVecMul(W_i_T, dL_da_i);
    const dz_C = matVecMul(W_C_T, dL_da_C);
    const dz_o = matVecMul(W_o_T, dL_da_o);

    const dL_dz_t = vecAdd(vecAdd(dz_f, dz_i), vecAdd(dz_C, dz_o));
    const dL_dh_prev = dL_dz_t.slice(0, H);
    const dL_dC_prev = hadamard(dL_dC_t, tr.f_t);

    const cellCarryNorm = l2Norm(cumulativeForget) / Math.sqrt(H);
    cumulativeForget = hadamard(cumulativeForget, tr.f_t);

    details[t] = {
      t: t + 1,
      forward: tr,
      y_hat,
      y_target,
      loss_t,
      dL_dy_hat,
      dL_dh_t,
      dL_dC_t,
      dL_do_t,
      dL_da_o,
      dL_df_t,
      dL_da_f,
      dL_di_t,
      dL_da_i,
      dL_dC_tilde,
      dL_da_C,
      dL_dh_prev,
      dL_dC_prev,
      cellCarryNorm,
    };

    dh_next = dL_dh_prev;
    dC_next = dL_dC_prev;
  }

  // Compute global gradient norm and optionally clip
  const allGradsFlat: number[] = [];
  const pushMat = (M: Matrix) => M.forEach((r) => r.forEach((v) => allGradsFlat.push(v)));
  const pushVec = (V: Vector) => V.forEach((v) => allGradsFlat.push(v));

  [dW_f, dW_i, dW_C, dW_o, dW_y].forEach(pushMat);
  [db_f, db_i, db_C, db_o, db_y].forEach(pushVec);

  const gradNormBeforeClip = l2Norm(allGradsFlat);
  const clipped = clipNorm > 0 && gradNormBeforeClip > clipNorm;
  const scale = clipped ? clipNorm / (gradNormBeforeClip + 1e-12) : 1;

  const scaleMat = (M: Matrix): Matrix => M.map((r) => r.map((v) => v * scale));
  const scaleVec = (V: Vector): Vector => V.map((v) => v * scale);

  const cGrads = {
    dW_f: scaleMat(dW_f), db_f: scaleVec(db_f),
    dW_i: scaleMat(dW_i), db_i: scaleVec(db_i),
    dW_C: scaleMat(dW_C), db_C: scaleVec(db_C),
    dW_o: scaleMat(dW_o), db_o: scaleVec(db_o),
    dW_y: scaleMat(dW_y), db_y: scaleVec(db_y),
  };

  const gradNormAfterClip = clipped ? clipNorm : gradNormBeforeClip;

  const applyMat = (W: Matrix, dW: Matrix): Matrix =>
    W.map((row, r) => row.map((val, c) => val - learningRate * dW[r][c]));
  const applyVec = (b: Vector, db: Vector): Vector =>
    b.map((val, i) => val - learningRate * db[i]);

  const updatedWeights: LSTMWeights = {
    inputSize: weights.inputSize,
    hiddenSize: weights.hiddenSize,
    forget: { W: applyMat(weights.forget.W, cGrads.dW_f), b: applyVec(weights.forget.b, cGrads.db_f) },
    input: { W: applyMat(weights.input.W, cGrads.dW_i), b: applyVec(weights.input.b, cGrads.db_i) },
    candidate: { W: applyMat(weights.candidate.W, cGrads.dW_C), b: applyVec(weights.candidate.b, cGrads.db_C) },
    output: { W: applyMat(weights.output.W, cGrads.dW_o), b: applyVec(weights.output.b, cGrads.db_o) },
  };

  const updatedReadout: ReadoutWeights = {
    W_y: applyMat(readout.W_y, cGrads.dW_y),
    b_y: applyVec(readout.b_y, cGrads.db_y),
  };

  return {
    steps: details,
    totalLoss,
    gradNormBeforeClip,
    gradNormAfterClip,
    clipped,
    grads: cGrads,
    updatedWeightsPreview: {
      weights: updatedWeights,
      readout: updatedReadout,
    },
  };
}

// ============================================================================
// Presets & Deterministic Weight Initializers
// ============================================================================

export function createPresetLSTM(hiddenSize: 1 | 2 | 3, inputSize: 1 | 2 | 3): {
  x_t: Vector;
  h_prev: Vector;
  C_prev: Vector;
  weights: LSTMWeights;
} {
  if (hiddenSize === 1 && inputSize === 1) {
    return {
      x_t: [0.8],
      h_prev: [0.4],
      C_prev: [0.6],
      weights: {
        inputSize: 1,
        hiddenSize: 1,
        forget: { W: [[0.5, 0.7]], b: [0.2] },
        input: { W: [[0.6, 0.9]], b: [-0.1] },
        candidate: { W: [[0.4, 0.8]], b: [0.05] },
        output: { W: [[0.7, 0.5]], b: [0.1] },
      },
    };
  }

  if (hiddenSize === 2 && inputSize === 2) {
    return {
      x_t: [0.9, -0.4],
      h_prev: [0.35, -0.25],
      C_prev: [0.8, -0.5],
      weights: {
        inputSize: 2,
        hiddenSize: 2,
        forget: {
          W: [
            [0.45, -0.2, 0.6, 0.15],
            [-0.15, 0.5, 0.25, -0.4],
          ],
          b: [0.3, 0.1],
        },
        input: {
          W: [
            [0.3, 0.25, 0.85, -0.3],
            [-0.2, 0.4, 0.1, 0.75],
          ],
          b: [-0.1, 0.2],
        },
        candidate: {
          W: [
            [0.5, -0.35, 0.7, 0.2],
            [0.15, 0.45, -0.3, 0.8],
          ],
          b: [0.0, 0.05],
        },
        output: {
          W: [
            [0.4, 0.2, 0.55, -0.15],
            [-0.25, 0.5, 0.3, 0.6],
          ],
          b: [0.15, -0.05],
        },
      },
    };
  }

  // General deterministic generator for any (hiddenSize, inputSize)
  const zDim = hiddenSize + inputSize;
  const makeGate = (seedOffset: number, biasVal: number): GateParams => {
    const W: Matrix = Array.from({ length: hiddenSize }, (_, r) =>
      Array.from({ length: zDim }, (_, c) => {
        const angle = (r + 1) * 1.37 + (c + 1) * 0.91 + seedOffset;
        return Number((Math.sin(angle) * 0.65).toFixed(2));
      })
    );
    const b: Vector = Array.from({ length: hiddenSize }, (_, r) =>
      Number((biasVal + r * 0.05).toFixed(2))
    );
    return { W, b };
  };

  return {
    x_t: Array.from({ length: inputSize }, (_, i) => Number((0.7 - i * 0.4).toFixed(2))),
    h_prev: Array.from({ length: hiddenSize }, (_, i) => Number((0.3 - i * 0.2).toFixed(2))),
    C_prev: Array.from({ length: hiddenSize }, (_, i) => Number((0.6 - i * 0.3).toFixed(2))),
    weights: {
      inputSize,
      hiddenSize,
      forget: makeGate(0.2, 0.25),
      input: makeGate(1.7, -0.05),
      candidate: makeGate(3.1, 0.0),
      output: makeGate(4.6, 0.1),
    },
  };
}

export function createPresetReadout(hiddenSize: number, outputSize = 1): ReadoutWeights {
  return {
    W_y: Array.from({ length: outputSize }, (_, r) =>
      Array.from({ length: hiddenSize }, (_, c) => Number((0.6 - r * 0.2 + c * 0.25).toFixed(2)))
    ),
    b_y: Array.from({ length: outputSize }, () => 0.05),
  };
}

// ============================================================================
// Client-side Real LSTM Sequence Trainer (Fallback / Instant Interactive Mode)
// ============================================================================

export interface TrainingSampleResult {
  epoch: number;
  trainLoss: number;
  valLoss: number;
}

export interface LocalTrainingOutput {
  history: TrainingSampleResult[];
  trainPredictions: number[];
  trainActuals: number[];
  valPredictions: number[];
  valActuals: number[];
  metrics: {
    mae: number;
    mse: number;
    rmse: number;
    r2: number;
  };
  sourceLabel: string;
}

export function computeRegressionMetrics(actuals: number[], preds: number[]) {
  const n = actuals.length;
  if (n === 0) return { mae: 0, mse: 0, rmse: 0, r2: 0 };
  let sumAbs = 0;
  let sumSq = 0;
  let meanY = 0;
  for (let i = 0; i < n; i++) meanY += actuals[i];
  meanY /= n;

  let ssTot = 0;
  for (let i = 0; i < n; i++) {
    const diff = preds[i] - actuals[i];
    sumAbs += Math.abs(diff);
    sumSq += diff * diff;
    const totDiff = actuals[i] - meanY;
    ssTot += totDiff * totDiff;
  }
  const mae = sumAbs / n;
  const mse = sumSq / n;
  const rmse = Math.sqrt(mse);
  const r2 = ssTot > 1e-12 ? 1 - sumSq / ssTot : 0;
  return { mae, mse, rmse, r2 };
}

export function generateDatasetSeries(
  kind: 'sine_wave' | 'temperature' | 'energy' | 'stock_synthetic',
  length = 120
): { values: number[]; labels: string[]; description: string } {
  const values: number[] = [];
  const labels: string[] = [];
  for (let i = 0; i < length; i++) {
    if (kind === 'sine_wave') {
      values.push(Math.sin(i * 0.28) * 0.75 + Math.cos(i * 0.11) * 0.25);
      labels.push(`t=${i}`);
    } else if (kind === 'temperature') {
      // Smooth diurnal + seasonal synthetic cycle (Celsius)
      const val = 20 + 6 * Math.sin((i / 24) * 2 * Math.PI) + 2.5 * Math.sin(i * 0.08) + 0.6 * Math.cos(i * 0.9);
      values.push(Number(val.toFixed(3)));
      labels.push(`Hr ${i}`);
    } else if (kind === 'energy') {
      // Daily load curve with morning and evening peaks (kWh)
      const phase = ((i % 24) / 24) * 2 * Math.PI;
      const val = 55 + 22 * Math.sin(phase - 1.2) + 12 * Math.sin(2 * phase) + 3 * Math.sin(i * 0.17);
      values.push(Number(val.toFixed(3)));
      labels.push(`H${i}`);
    } else {
      // Deterministic bounded random-walk-like educational curve (not real market data)
      const prev = i === 0 ? 100 : values[i - 1];
      const step = Math.sin(i * 0.43) * 1.4 + Math.cos(i * 0.19) * 0.9 + 0.12;
      values.push(Number((prev + step).toFixed(3)));
      labels.push(`Day ${i + 1}`);
    }
  }
  const descriptions: Record<typeof kind, string> = {
    sine_wave: 'Composite Harmonic Oscillator (educational synthetic signal)',
    temperature: 'Hourly Temperature Cycle (°C, educational synthetic weather trace)',
    energy: 'Grid Energy Demand (kWh, dual-peak diurnal pattern)',
    stock_synthetic: 'Synthetic Trended Price Index (educational demonstration only — not financial advice)',
  };
  return { values, labels, description: descriptions[kind] };
}

export function trainLocalLSTM(params: {
  series: number[];
  sequenceLength: number;
  hiddenUnits: number;
  epochs: number;
  learningRate: number;
}): LocalTrainingOutput {
  const { series, sequenceLength, hiddenUnits, epochs, learningRate } = params;
  // Normalize to [-1, 1] using training partition only (prevent data leakage!)
  const splitIdx = Math.floor(series.length * 0.75);
  const trainRaw = series.slice(0, splitIdx);
  const minVal = Math.min(...trainRaw);
  const maxVal = Math.max(...trainRaw);
  const span = Math.max(maxVal - minVal, 1e-6);
  const norm = (v: number) => ((v - minVal) / span) * 2 - 1;
  const denorm = (n: number) => ((n + 1) / 2) * span + minVal;

  const normSeries = series.map(norm);

  const makeWindows = (start: number, end: number) => {
    const X: Vector[][] = [];
    const y: number[] = [];
    for (let i = start; i + sequenceLength < end; i++) {
      const win: Vector[] = [];
      for (let j = 0; j < sequenceLength; j++) {
        win.push([normSeries[i + j]]);
      }
      X.push(win);
      y.push(normSeries[i + sequenceLength]);
    }
    return { X, y };
  };

  const trainData = makeWindows(0, splitIdx);
  const valData = makeWindows(Math.max(0, splitIdx - sequenceLength), series.length);

  const H = Math.min(Math.max(hiddenUnits, 2), 8);
  const preset = createPresetLSTM(H as 1 | 2 | 3, 1);
  let weights: LSTMWeights = preset.weights;
  let readout: ReadoutWeights = createPresetReadout(H, 1);

  const history: TrainingSampleResult[] = [];

  const evalMSE = (X: Vector[][], Y: number[]) => {
    if (X.length === 0) return 0;
    let sum = 0;
    for (let i = 0; i < X.length; i++) {
      const tr = lstmForwardSequence(X[i], weights);
      const lastH = tr[tr.length - 1].h_t;
      const pred = vecAdd(matVecMul(readout.W_y, lastH), readout.b_y)[0];
      const diff = pred - Y[i];
      sum += diff * diff;
    }
    return sum / X.length;
  };

  const clampedEpochs = Math.min(Math.max(epochs, 5), 60);
  for (let ep = 1; ep <= clampedEpochs; ep++) {
    for (let i = 0; i < trainData.X.length; i++) {
      const seq = trainData.X[i];
      const targets = seq.map((_, idx) =>
        idx === seq.length - 1 ? [trainData.y[i]] : [seq[idx + 1][0]]
      );
      const bptt = lstmBPTT(seq, targets, weights, readout, {
        learningRate,
        clipNorm: 2.0,
      });
      weights = bptt.updatedWeightsPreview.weights;
      readout = bptt.updatedWeightsPreview.readout;
    }
    history.push({
      epoch: ep,
      trainLoss: Number(evalMSE(trainData.X, trainData.y).toFixed(5)),
      valLoss: Number(evalMSE(valData.X, valData.y).toFixed(5)),
    });
  }

  const predictSet = (X: Vector[][]) =>
    X.map((seq) => {
      const tr = lstmForwardSequence(seq, weights);
      const lastH = tr[tr.length - 1].h_t;
      return denorm(vecAdd(matVecMul(readout.W_y, lastH), readout.b_y)[0]);
    });

  const trainPredictions = predictSet(trainData.X);
  const trainActuals = trainData.y.map(denorm);
  const valPredictions = predictSet(valData.X);
  const valActuals = valData.y.map(denorm);

  return {
    history,
    trainPredictions,
    trainActuals,
    valPredictions,
    valActuals,
    metrics: computeRegressionMetrics(valActuals, valPredictions),
    sourceLabel: 'Real In-Browser LSTM BPTT Training (TypeScript Numerical Engine)',
  };
}
