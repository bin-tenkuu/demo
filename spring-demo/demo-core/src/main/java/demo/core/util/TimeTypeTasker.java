package demo.core.util;

import demo.core.enums.TimeType;
import lombok.Getter;
import lombok.RequiredArgsConstructor;
import lombok.ToString;
import lombok.extern.slf4j.Slf4j;
import org.jetbrains.annotations.Contract;

import java.time.Duration;
import java.time.LocalDateTime;
import java.time.temporal.ChronoUnit;
import java.util.*;
import java.util.concurrent.ConcurrentSkipListMap;

/**
 * 按添加的时间倒叙开始运行，
 *
 * @author bin
 * @since 2026/10/28
 */
@Slf4j
@RequiredArgsConstructor
public class TimeTypeTasker implements Runnable {
    /// 用于计算的枚举，未写明的枚举不会进入计算，写明的枚举按顺序依次计算
    private static final TimeType[] USED = {
            TimeType.min15, TimeType.hour, TimeType.day, TimeType.month, TimeType.year,};
    private static final EnumSet<TimeType> NONE_SET = EnumSet.noneOf(TimeType.class);
    private static final EnumSet<TimeType> USED_SET = NONE_SET.clone();

    static {
        USED_SET.addAll(Arrays.asList(USED));
    }

    public static EnumSet<TimeType> usedSet() {
        return USED_SET.clone();
    }

    private final ConcurrentSkipListMap<LocalDateTime, EnumSet<TimeType>> calcTime = new ConcurrentSkipListMap<>();
    private final AverageTracker averageTracker = new AverageTracker();
    private final String name;
    private final Task task;

    private volatile boolean running = false;

    public void clear() {
        calcTime.clear();
    }

    public List<CalcTimeView> getCalcTime() {
        return getCalcTime(calcTime.keySet(), averageTracker);
    }

    public void merge(LocalDateTime time, TimeType timeType) {
        var dateTime = timeType.truncatedTo(time);
        calcTime.compute(dateTime, (k, set) -> {
            if (set == null) {
                set = NONE_SET.clone();
            }
            set.add(timeType);
            return set;
        });
    }

    public void addDateTime(LocalDateTime time, EnumSet<TimeType> timeTypes) {
        var curr = TimeType.min15.truncatedTo(time);
        var next = TimeType.min15.addTo(curr);
        if (timeTypes.contains(TimeType.min15)) {
            merge(curr, TimeType.min15);
        }
        if (next.getMinute() > 0) {
            return;
        }
        // 每小时第45分钟
        if (timeTypes.contains(TimeType.hour)) {
            merge(curr, TimeType.hour);
        }
        if (next.getHour() > 0) {
            return;
        }
        // 每天第23小时45分钟
        if (timeTypes.contains(TimeType.day)) {
            merge(curr, TimeType.day);
        }
        if (next.getDayOfMonth() > 1) {
            return;
        }
        // 每月最后一天23小时45分钟
        if (timeTypes.contains(TimeType.month)) {
            merge(curr, TimeType.month);
        }
        // 每月最后一天23小时45分钟 重算每年数据
        if (timeTypes.contains(TimeType.year)) {
            merge(curr, TimeType.year);
        }
    }

    public void start() {
        if (running) {
            // 设计上不处理丢失唤醒：run() 判空之后、finally 里把 running 置回 false 之前新增的任务，
            // 会被这里的守卫挡掉，由周期任务在下一轮重新触发补跑。属有意为之，不是缺陷。
            return;
        }
        synchronized (this) {
            if (running) {
                return;
            }
            running = true;
        }
        try {
            new Thread(this, name).start();
        } catch (Exception e) {
            running = false;
            log.error("公式计算 {}：启动失败", name, e);
        }
    }

    public void run() {
        log.info("公式计算 {}：启动", name);
        try {
            while (!calcTime.isEmpty()) {
                var entry = calcTime.pollLastEntry();
                if (entry == null) {
                    // 竞态条件下可能为空
                    continue;
                }
                var date = entry.getKey();
                var set = entry.getValue();
                try {
                    var start = System.currentTimeMillis();
                    for (var type : USED) {
                        if (set.contains(type)) {
                            task.calc(date, type);
                            set.remove(type);
                        }
                    }
                    var duration = System.currentTimeMillis() - start;
                    averageTracker.addDuration(duration);
                    log.info("公式计算 {}：计算耗时：{} ms, 平均耗时：{}ms",
                            name, duration, (int) averageTracker.getAverage());
                } catch (InterruptedException e) {
                    throw e;
                } catch (Exception e) {
                    log.error("公式计算 {}：未处理的错误，重新入队", name, e);
                    // 用 merge 合并同一时间桶上并发新增的粒度，避免 put 直接覆盖导致丢任务
                    calcTime.merge(date, set, (oldSet, retrySet) -> {
                        oldSet.addAll(retrySet);
                        return oldSet;
                    });
                }
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            log.warn("公式计算 {}：线程中断", name);
        } finally {
            // 同样不在这里补一次唤醒：本轮漏掉的待算任务留给周期任务下一轮补跑
            running = false;
            log.info("公式计算 {}：结束", name);
        }
    }

    public static List<CalcTimeView> getCalcTime(Collection<LocalDateTime> keys, AverageTracker averageTracker) {
        var list = new ArrayList<CalcTimeView>();
        var iterator = keys.iterator();
        if (!iterator.hasNext()) {
            return list;
        }

        var start = iterator.next();
        var end = start;
        var count = 1;

        while (iterator.hasNext()) {
            var next = iterator.next();
            if (end.until(next, ChronoUnit.MINUTES) == 15) {
                end = next;
                count++;
                continue;
            }
            list.add(createCalcTimeView(start, end, count, averageTracker));
            start = next;
            end = next;
            count = 1;
        }
        list.add(createCalcTimeView(start, end, count, averageTracker));
        return list;
    }

    private static CalcTimeView createCalcTimeView(
            LocalDateTime start, LocalDateTime end, int count, AverageTracker averageTracker
    ) {
        var millis = Math.round(averageTracker.getAverage() * count);
        return new CalcTimeView(TimeType.min15, start, end, Duration.ofMillis(millis));
    }

    public static TimeType getFrom(TimeType to) {
        return switch (to) {
            case hour -> TimeType.min15;
            case day -> TimeType.hour;
            case month -> TimeType.day;
            case year -> TimeType.month;
            default -> null;
        };
    }

    public static LocalDateTime getEnd(LocalDateTime start, TimeType to, TimeType from) {
        return from.addTo(to.addTo(start, 1), -1);
    }

    @FunctionalInterface
    public interface Task {
        /// 虽然可以抛出任意异常，但除中断异常以外，其他异常都会导致该方法以相同参数重新运行
        void calc(LocalDateTime start, TimeType to) throws Exception;
    }

    @Contract(pure = true)
    public static Task sleep(long millis) {
        return (start, to) -> {
            if (to == TimeType.min15) {
                System.out.printf("time = %s, to = %s\n", start, to);
            } else {
                TimeType from = getFrom(to);
                if (from == null) {
                    return;
                }
                var end = getEnd(start, to, from);
                System.out.printf("time = %s ~ %s, from = %s, to = %s\n", start, end, from, to);
            }
            Thread.sleep(millis);
        };
    }

    @Getter
    @RequiredArgsConstructor
    @ToString
    public static class CalcTimeView {
        private final TimeType timeType;
        private final LocalDateTime start;
        private final LocalDateTime end;
        /// 预计耗时，使用 averageTracker 乘具体数量
        private final Duration calcTime;
    }
}
