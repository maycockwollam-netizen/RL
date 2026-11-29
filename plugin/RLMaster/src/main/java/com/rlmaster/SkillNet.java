package com.rlmaster;

import java.util.List;

/** Tiny Tanh-MLP inference (the make_policy network: in->64->64->out). */
public class SkillNet {
    public final String id;
    public final int inDim;
    public final int outDim;
    private final double[][] w1, w2, w3; // input-major (rows=in, cols=out)
    private final double[] b1, b2, b3;

    public SkillNet(String id, int inDim, int outDim,
                    List<List<Double>> w1, List<Double> b1,
                    List<List<Double>> w2, List<Double> b2,
                    List<List<Double>> w3, List<Double> b3) {
        this.id = id;
        this.inDim = inDim;
        this.outDim = outDim;
        this.w1 = toMat(w1); this.b1 = toVec(b1);
        this.w2 = toMat(w2); this.b2 = toVec(b2);
        this.w3 = toMat(w3); this.b3 = toVec(b3);
    }

    private static double[][] toMat(List<List<Double>> m) {
        double[][] r = new double[m.size()][m.get(0).size()];
        for (int i = 0; i < m.size(); i++) {
            List<Double> row = m.get(i);
            for (int j = 0; j < row.size(); j++) r[i][j] = row.get(j);
        }
        return r;
    }

    private static double[] toVec(List<Double> v) {
        double[] r = new double[v.size()];
        for (int i = 0; i < v.size(); i++) r[i] = v.get(i);
        return r;
    }

    private static double tanh(double x) {
        double e = Math.exp(2 * x);
        return (e - 1) / (e + 1);
    }

    public double[] logits(double[] x) {
        if (x.length != inDim) throw new IllegalArgumentException("obs dim " + x.length + " != " + inDim);
        int h1n = b1.length;
        double[] h1 = new double[h1n];
        for (int j = 0; j < h1n; j++) {
            double s = b1[j];
            for (int i = 0; i < inDim; i++) s += x[i] * w1[i][j];
            h1[j] = tanh(s);
        }
        int h2n = b2.length;
        double[] h2 = new double[h2n];
        for (int k = 0; k < h2n; k++) {
            double s = b2[k];
            for (int j = 0; j < h1n; j++) s += h1[j] * w2[j][k];
            h2[k] = tanh(s);
        }
        double[] out = new double[outDim];
        for (int l = 0; l < outDim; l++) {
            double s = b3[l];
            for (int k = 0; k < h2n; k++) s += h2[k] * w3[k][l];
            out[l] = s;
        }
        return out;
    }

    public int predict(double[] x) {
        double[] o = logits(x);
        int best = 0;
        for (int i = 1; i < o.length; i++) if (o[i] > o[best]) best = i;
        return best;
    }
}