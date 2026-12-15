package demo.core.util;

import demo.core.enums.TimeType;
import lombok.Getter;
import lombok.RequiredArgsConstructor;
import lombok.Setter;
import lombok.ToString;
import lombok.extern.slf4j.Slf4j;
import org.jetbrains.annotations.NotNull;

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

    public static EnumSet<TimeType> noneSet() {
        return NONE_SET.clone();
    }

    public static EnumSet<TimeType> usedSet() {
        return USED_SET.clone();
    }

    private final ConcurrentSkipListMap<LocalDateTime, Context> calcTime = new ConcurrentSkipListMap<>();
    private final AverageTracker averageTracker = new AverageTracker();
    private final String name;
    private final Task task;

    @Getter
    @Setter
    private int retryTimes = 10;
    private volatile boolean running = false;

    /// 清除当前计算队列，下一轮计算将会在计算结束后再次进入队列，可能需要调用2次
    public void clear() {
        calcTime.clear();
    }

    /// 只读取当前计算时间并返回估算结构，不考虑多线程问题
    public List<CalcTimeView> getCalcTime() {
        return getCalcTime(calcTime.keySet(), averageTracker);
    }

    public void merge(LocalDateTime time, TimeType timeType) {
        var dateTime = timeType.truncatedTo(time);
        calcTime.compute(dateTime, (k, set) -> {
            if (set == null) {
                set = new Context(k);
            }
            set.add(timeType);
            return set;
        });
    }

    private void merge(Context context) {
        // 用 merge 合并同一时间桶上并发新增的粒度，避免 put 直接覆盖导致丢任务
        calcTime.merge(context.dateTime, context, (old, value) -> {
            old.addAll(value);
            old.retryTimes += value.retryTimes;
            return old;
        });
    }

    public void addDateTime(LocalDateTime time) {
        addDateTime(time, usedSet());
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
        // 每月最后一天23小时45分钟 每年计算12次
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
        var nextRound = new ArrayList<Context>();
        try {
            while (!calcTime.isEmpty()) {
                var entry = calcTime.pollLastEntry();
                if (entry == null) {
                    // 竞态条件下可能为空
                    continue;
                }
                var date = entry.getKey();
                var context = entry.getValue();
                var start = System.currentTimeMillis();
                for (var type : USED) {
                    context.reset();
                    if (context.contains(type)) {
                        try {
                            task.calc(date, type, context);
                        } catch (InterruptedException e) {
                            merge(context);
                            throw e;
                        } catch (Exception e) {
                            log.error("公式计算 {}：未处理的错误，重新入队", name, e);
                            context.retry();
                        }
                        if (context.result == Context.FINAL) {
                            context.retryTimes = 0;
                            context.remove(type);
                            continue;
                        }
                        context.retryTimes++;
                        if (context.retryTimes >= retryTimes) {
                            // 细粒度失败时默认粗粒度也失败
                            log.warn("公式计算 {}：重试达到 {} 次，datetime:{} type:{}", name, retryTimes, date, type);
                            break;
                        }
                        if (context.result == Context.RETRY) {
                            // 所有重试全部排到下一轮计算
                            nextRound.add(context);
                        }
                        break;
                    }
                }
                var duration = System.currentTimeMillis() - start;
                averageTracker.addDuration(duration);
                log.info("公式计算 {}：计算耗时：{} ms, 平均耗时：{}ms",
                        name, duration, (int) averageTracker.getAverage());
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            log.warn("公式计算 {}：线程中断", name);
        } finally {
            // 不在这里补一次唤醒：本轮漏掉的待算任务留给周期任务下一轮补跑
            running = false;
            log.info("公式计算 {}：结束, nextRound.size: {}", name, nextRound.size());
            for (var afterAll : nextRound) {
                merge(afterAll);
            }
            nextRound.clear();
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
        void calc(LocalDateTime start, TimeType to, Context context) throws InterruptedException;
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

    public static class Context {
        /// 结束（默认）
        public static final byte FINAL = 0;
        /// 重试
        public static final byte RETRY = 1;

        private final LocalDateTime dateTime;
        private final EnumSet<TimeType> typeSet = noneSet();
        private byte result = FINAL;
        private int retryTimes = 0;

        public Context(LocalDateTime dateTime) {
            this.dateTime = dateTime;
        }

        public void add(TimeType timeType) {
            typeSet.add(timeType);
        }

        public boolean contains(TimeType o) {
            return typeSet.contains(o);
        }

        public void remove(TimeType o) {
            typeSet.remove(o);
        }

        public void addAll(@NotNull Context c) {
            typeSet.addAll(c.typeSet);
        }

        public void reset() {
            result = FINAL;
        }

        public void retry() {
            result = RETRY;
        }
    }
}
