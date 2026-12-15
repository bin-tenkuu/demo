package demo.starter.task;

import demo.core.enums.TimeType;
import demo.core.util.TimeTypeTasker;
import lombok.RequiredArgsConstructor;
import org.springframework.beans.factory.InitializingBean;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

import java.time.LocalDateTime;
import java.util.EnumSet;
import java.util.List;

/**
 * @author bin
 * @since 2026/10/28
 */
@Component
@RequiredArgsConstructor
public class FormulaTask implements TimeTypeTasker.Task, InitializingBean {
    private static TimeTypeTasker instance;

    @Override
    public void afterPropertiesSet() {
        instance = new TimeTypeTasker("FormulaTask", this);
        instance.setRetryTimes(5);
    }

    @Override
    public void calc(LocalDateTime start, TimeType to, TimeTypeTasker.Context context) throws InterruptedException {
        if (to == TimeType.min15) {
            System.out.printf("time = %s, to = %s\n", start, to);
        } else {
            TimeType from = TimeTypeTasker.getFrom(to);
            if (from == null) {
                return;
            }
            var end = TimeTypeTasker.getEnd(start, to, from);
            System.out.printf("time = %s ~ %s, from = %s, to = %s\n", start, end, from, to);
        }
        Thread.sleep(100);
    }

    public static void clear() {
        instance.clear();
    }

    public static List<TimeTypeTasker.CalcTimeView> getCalcTime() {
        return instance.getCalcTime();
    }

    public static void addDateTime(LocalDateTime time) {
        instance.addDateTime(time);
    }

    public static void addDateTime(LocalDateTime time, EnumSet<TimeType> timeTypes) {
        instance.addDateTime(time, timeTypes);
    }

    public static void start() {
        instance.start();
    }

    @Scheduled(cron = "0 5/15 * * * *")
    public void every15Minute() {
        instance.addDateTime(LocalDateTime.now());
        instance.start();
    }

    public static void main(String[] args) throws InterruptedException {
        new FormulaTask().afterPropertiesSet();
        instance.addDateTime(LocalDateTime.now());
        instance.clear();
        var start = LocalDateTime.of(2020, 1, 1, 23, 0);
        var end = start.plusHours(1);
        for (var curr = start; curr.isBefore(end); curr = curr.plusMinutes(15)) {
            instance.addDateTime(curr);
        }
        System.out.println(instance.getCalcTime());
        instance.start();
        Thread.sleep(1000);
    }
}
