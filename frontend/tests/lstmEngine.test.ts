import { describe, expect, it } from 'vitest';
import {
  createPresetLSTM,
  createPresetReadout,
  lstmBPTT,
  lstmForwardSequence,
  lstmStep,
  matMul,
  matVecMul,
  rnnForwardSequence,
  sigmoid,
  tanhAct,
  trainLocalLSTM,
  vecAdd,
} from '../src/math/lstmEngine';

describe('LSTM Mathematical Engine', () => {
  it('computes exact single-step LSTM equations against hand-verified reference values', () => {
    const preset = createPresetLSTM(1, 1);
    const trace = lstmStep(preset);

    // z_t = [0.4, 0.8]
    expect(trace.z_t).toEqual([0.4, 0.8]);

    // a_f = 0.5*0.4 + 0.7*0.8 + 0.2 = 0.2 + 0.56 + 0.2 = 0.96
    expect(trace.a_f[0]).toBeCloseTo(0.96, 10);
    expect(trace.f_t[0]).toBeCloseTo(sigmoid(0.96), 10);

    // a_i = 0.6*0.4 + 0.9*0.8 - 0.1 = 0.24 + 0.72 - 0.1 = 0.86
    expect(trace.a_i[0]).toBeCloseTo(0.86, 10);
    expect(trace.i_t[0]).toBeCloseTo(sigmoid(0.86), 10);

    // a_C = 0.4*0.4 + 0.8*0.8 + 0.05 = 0.16 + 0.64 + 0.05 = 0.85
    expect(trace.a_C[0]).toBeCloseTo(0.85, 10);
    expect(trace.C_tilde[0]).toBeCloseTo(tanhAct(0.85), 10);

    const expectedRetained = sigmoid(0.96) * 0.6;
    const expectedAdded = sigmoid(0.86) * tanhAct(0.85);
    const expectedC = expectedRetained + expectedAdded;
    expect(trace.retainedMemory[0]).toBeCloseTo(expectedRetained, 10);
    expect(trace.addedMemory[0]).toBeCloseTo(expectedAdded, 10);
    expect(trace.C_t[0]).toBeCloseTo(expectedC, 10);

    // a_o = 0.7*0.4 + 0.5*0.8 + 0.1 = 0.28 + 0.40 + 0.1 = 0.78
    expect(trace.a_o[0]).toBeCloseTo(0.78, 10);
    expect(trace.o_t[0]).toBeCloseTo(sigmoid(0.78), 10);
    expect(trace.h_t[0]).toBeCloseTo(sigmoid(0.78) * tanhAct(expectedC), 10);
  });

  it('throws clear validation errors on dimension mismatch', () => {
    const preset = createPresetLSTM(2, 2);
    expect(() =>
      lstmStep({
        ...preset,
        x_t: [0.5], // wrong dim
      })
    ).toThrow(/x_t length/);

    expect(() => matMul([[1, 2]], [[1, 2]])).toThrow(/dimension mismatch/i);
  });

  it('matches numerical finite-difference gradients in BPTT', () => {
    const preset = createPresetLSTM(2, 2);
    const readout = createPresetReadout(2, 1);
    const sequence = [
      [0.5, -0.3],
      [0.2, 0.8],
      [-0.4, 0.1],
    ];
    const targets = [[0.4], [-0.2], [0.6]];

    const res = lstmBPTT(sequence, targets, preset.weights, readout, {
      learningRate: 0.05,
      clipNorm: 0, // disable clipping for exact gradient check
    });

    const evalLoss = (w: typeof preset.weights, r: typeof readout) => {
      const tr = lstmForwardSequence(sequence, w);
      let loss = 0;
      for (let t = 0; t < tr.length; t++) {
        const yHat = vecAdd(matVecMul(r.W_y, tr[t].h_t), r.b_y);
        const diff = yHat[0] - targets[t][0];
        loss += 0.5 * diff * diff;
      }
      return loss;
    };

    const eps = 1e-6;
    // Check dW_f[0][2], dW_i[1][1], dW_C[0][0], dW_o[1][3], db_f[0], dW_y[0][1]
    const checkParam = (
      getter: (w: typeof preset.weights, r: typeof readout) => number,
      setter: (w: typeof preset.weights, r: typeof readout, v: number) => void,
      analytical: number
    ) => {
      const wPlus = structuredClone(preset.weights);
      const rPlus = structuredClone(readout);
      const wMinus = structuredClone(preset.weights);
      const rMinus = structuredClone(readout);
      const orig = getter(preset.weights, readout);
      setter(wPlus, rPlus, orig + eps);
      setter(wMinus, rMinus, orig - eps);
      const numGrad = (evalLoss(wPlus, rPlus) - evalLoss(wMinus, rMinus)) / (2 * eps);
      expect(analytical).toBeCloseTo(numGrad, 6);
    };

    checkParam(
      (w) => w.forget.W[0][2],
      (w, _r, v) => { w.forget.W[0][2] = v; },
      res.grads.dW_f[0][2]
    );
    checkParam(
      (w) => w.input.W[1][1],
      (w, _r, v) => { w.input.W[1][1] = v; },
      res.grads.dW_i[1][1]
    );
    checkParam(
      (w) => w.candidate.W[0][0],
      (w, _r, v) => { w.candidate.W[0][0] = v; },
      res.grads.dW_C[0][0]
    );
    checkParam(
      (w) => w.output.W[1][3],
      (w, _r, v) => { w.output.W[1][3] = v; },
      res.grads.dW_o[1][3]
    );
    checkParam(
      (w) => w.forget.b[0],
      (w, _r, v) => { w.forget.b[0] = v; },
      res.grads.db_f[0]
    );
    checkParam(
      (_w, r) => r.W_y[0][1],
      (_w, r, v) => { r.W_y[0][1] = v; },
      res.grads.dW_y[0][1]
    );
  });

  it('runs Simple RNN forward sequence and local LSTM trainer cleanly', () => {
    const rnnOut = rnnForwardSequence(
      [[0.5], [-0.2], [0.8], [0.1], [-0.6]],
      {
        inputSize: 1,
        hiddenSize: 2,
        outputSize: 1,
        W_hh: [[0.4, -0.2], [0.1, 0.5]],
        W_xh: [[0.7], [-0.4]],
        b_h: [0.0, 0.1],
        W_hy: [[0.6, -0.3]],
        b_y: [0.0],
      }
    );
    expect(rnnOut).toHaveLength(5);
    expect(Math.abs(rnnOut[4].h_t[0])).toBeLessThanOrEqual(1);

    const series = Array.from({ length: 60 }, (_, i) => Math.sin(i * 0.25));
    const trained = trainLocalLSTM({
      series,
      sequenceLength: 5,
      hiddenUnits: 3,
      epochs: 12,
      learningRate: 0.05,
    });
    expect(trained.history).toHaveLength(12);
    expect(trained.history[11].trainLoss).toBeLessThan(trained.history[0].trainLoss);
  });
});
