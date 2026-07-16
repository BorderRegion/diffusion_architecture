package com.borderregion.litai;

final class Hilbert3D {
    private static final int BITS = 6;
    private static final int DIMENSIONS = 3;

    private Hilbert3D() {
    }

    static long index(int x, int y, int z) {
        int[] transposed = {x, y, z};
        int mask = 1 << (BITS - 1);
        for (int q = mask; q > 1; q >>= 1) {
            int p = q - 1;
            for (int i = 0; i < DIMENSIONS; i++) {
                if ((transposed[i] & q) != 0) {
                    transposed[0] ^= p;
                } else {
                    int t = (transposed[0] ^ transposed[i]) & p;
                    transposed[0] ^= t;
                    transposed[i] ^= t;
                }
            }
        }
        for (int i = 1; i < DIMENSIONS; i++) {
            transposed[i] ^= transposed[i - 1];
        }
        int t = 0;
        for (int q = mask; q > 1; q >>= 1) {
            if ((transposed[DIMENSIONS - 1] & q) != 0) {
                t ^= q - 1;
            }
        }
        for (int i = 0; i < DIMENSIONS; i++) {
            transposed[i] ^= t;
        }

        long result = 0L;
        for (int bit = BITS - 1; bit >= 0; bit--) {
            for (int i = 0; i < DIMENSIONS; i++) {
                result = (result << 1) | ((transposed[i] >> bit) & 1);
            }
        }
        return result;
    }
}
