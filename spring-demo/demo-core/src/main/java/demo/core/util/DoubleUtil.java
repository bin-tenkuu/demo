package demo.core.util;

import org.jetbrains.annotations.Nullable;

/**
 * @author bin
 * @since 2025/12/23
 */
public final class DoubleUtil {
    // region value

    public static double toDouble(Double v) {
        return v == null ? 0 : v;
    }

    public static float toFloat(Double v) {
        return v == null ? 0 : v.floatValue();
    }

    public static long toLong(Double v) {
        return v == null ? 0 : v.longValue();
    }

    public static int toInt(Double v) {
        return v == null ? 0 : v.intValue();
    }

    public static short toShort(Double v) {
        return v == null ? 0 : v.shortValue();
    }

    public static byte toByte(Double v) {
        return v == null ? 0 : v.byteValue();
    }

    public static boolean toBoolean(Double v) {
        return v != null && v != 0;
    }

    // endregion
    // region valueOf

    @Nullable
    public static Double valueOf(@Nullable String v) {
        return v == null ? null : Double.valueOf(v);
    }

    public static Double valueOf(double v) {
        return v;
    }

    @Nullable
    public static Double valueOf(@Nullable Double v) {
        return v;
    }

    public static Double valueOf(float v) {
        return (double) v;
    }

    @Nullable
    public static Double valueOf(@Nullable Float v) {
        return v == null ? null : Double.valueOf(v);
    }

    public static Double valueOf(long v) {
        return (double) v;
    }

    @Nullable
    public static Double valueOf(@Nullable Long v) {
        return v == null ? null : Double.valueOf(v);
    }

    public static Double valueOf(int v) {
        return (double) v;
    }

    @Nullable
    public static Double valueOf(@Nullable Integer v) {
        return v == null ? null : Double.valueOf(v);
    }

    public static Double valueOf(short v) {
        return (double) v;
    }

    @Nullable
    public static Double valueOf(@Nullable Short v) {
        return v == null ? null : Double.valueOf(v);
    }

    public static Double valueOf(byte v) {
        return (double) v;
    }

    @Nullable
    public static Double valueOf(@Nullable Byte v) {
        return v == null ? null : Double.valueOf(v);
    }

    public static Double valueOf(boolean v) {
        return (double) (v ? 1 : 0);
    }

    @Nullable
    public static Double valueOf(@Nullable Boolean v) {
        return v == null ? null : (double) (v ? 1 : 0);
    }

    // endregion
    // region default

    public static Double ifNull(Double v) {
        return v == null ? 0.0 : v;
    }

    public static Double ifNull(Double v, double defaultValue) {
        return v == null ? valueOf(defaultValue) : v;
    }

    public static Double ifNull(Double v, Double defaultValue) {
        return v == null ? valueOf(defaultValue) : v;
    }

    public static Double ifNull(Double v, float defaultValue) {
        return v == null ? valueOf(defaultValue) : v;
    }

    public static Double ifNull(Double v, Float defaultValue) {
        return v == null ? valueOf(defaultValue) : v;
    }

    public static Double ifNull(Double v, long defaultValue) {
        return v == null ? valueOf(defaultValue) : v;
    }

    public static Double ifNull(Double v, Long defaultValue) {
        return v == null ? valueOf(defaultValue) : v;
    }

    public static Double ifNull(Double v, int defaultValue) {
        return v == null ? valueOf(defaultValue) : v;
    }

    public static Double ifNull(Double v, Integer defaultValue) {
        return v == null ? valueOf(defaultValue) : v;
    }

    public static Double ifNull(Double v, short defaultValue) {
        return v == null ? valueOf(defaultValue) : v;
    }

    public static Double ifNull(Double v, Short defaultValue) {
        return v == null ? valueOf(defaultValue) : v;
    }

    public static Double ifNull(Double v, byte defaultValue) {
        return v == null ? valueOf(defaultValue) : v;
    }

    public static Double ifNull(Double v, Byte defaultValue) {
        return v == null ? valueOf(defaultValue) : v;
    }

    public static Double ifNull(Double v, boolean defaultValue) {
        return v == null ? valueOf(defaultValue) : v;
    }

    public static Double ifNull(Double v, Boolean defaultValue) {
        return v == null ? valueOf(defaultValue) : v;
    }

    // endregion
    // region add

    @Nullable
    public static Double add(@Nullable Double v1, @Nullable Double v2) {
        if (v1 == null) {
            return v2;
        }
        if (v2 == null) {
            return v1;
        }
        return v1 + (v2);
    }

    @Nullable
    public static Double add(@Nullable Double v1, @Nullable Double... vs) {
        var sum = v1;
        for (var v : vs) {
            if (v == null) {
                continue;
            }
            if (sum == null) {
                sum = v;
            } else {
                sum = sum + (v);
            }
        }
        return sum;
    }

    // endregion
    // region sub
    @Nullable
    public static Double neg(@Nullable Double v) {
        return v == null ? null : -v;
    }

    @Nullable
    public static Double sub(@Nullable Double v1, @Nullable Double v2) {
        if (v2 == null) {
            return v1;
        }
        if (v1 == null) {
            return -v2;
        }
        return v1 - (v2);
    }

    // endregion
    // region mul

    @Nullable
    public static Double mul(@Nullable Double v1, @Nullable Double v2) {
        if (v1 == null || v2 == null) {
            return null;
        }
        return v1 * (v2);
    }

    public static Double mul(Double v1, Double... vs) {
        if (v1 == null) {
            return null;
        }
        var mul = v1;
        for (var v : vs) {
            if (v == null) {
                return null;
            }
            mul = mul * (v);
        }
        return mul;
    }

    // endregion
    // region div

    @Nullable
    public static Double div(@Nullable Double v1, @Nullable Double v2) {
        if (v1 == null || v2 == null) {
            return null;
        }
        if (v2 == 0) {
            return 0.0;
        }
        return v1 / (v2);
    }

    // endregion
    // region other
    @Nullable
    public static Double max(@Nullable Double v1, @Nullable Double v2) {
        if (v1 == null) {
            return v2;
        }
        if (v2 == null) {
            return v1;
        }
        return v1.compareTo(v2) >= 0 ? v1 : v2;
    }

    @Nullable
    public static Double min(@Nullable Double v1, @Nullable Double v2) {
        if (v1 == null) {
            return v2;
        }
        if (v2 == null) {
            return v1;
        }
        return v1.compareTo(v2) <= 0 ? v1 : v2;
    }

    @Nullable
    public static Double positive(Double v) {
        if (v == null || v < 0) {
            return null;
        }
        return v;
    }

    @Nullable
    public static Double negative(Double v) {
        if (v == null || v > 0) {
            return null;
        }
        return -v;
    }

    @Nullable
    public static Double abs(Double v) {
        if (v == null) {
            return null;
        }
        return Math.abs(v);
    }

    // endregion
}
