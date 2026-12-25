package demo.starter.util;

import java.util.Arrays;
import java.util.Set;

public final class SortedLongSet {
    private final long[] values; // 已排序、已去重

    public SortedLongSet(Set<Long> set) {
        if (set == null) {
            this.values = new long[0];
            return;
        }
        this.values = set.stream().mapToLong(Long::longValue).toArray();
        Arrays.sort(this.values);
    }

    public boolean contains(long v) {
        return Arrays.binarySearch(values, v) >= 0;
    }

    public int size() {
        return values.length;
    }
}
