package demo.core.task;

import demo.core.util.TimeTypeTasker;
import lombok.RequiredArgsConstructor;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

import java.time.LocalDateTime;

/**
 * @author bin
 * @since 2026/10/28
 */
@Component
@RequiredArgsConstructor
public class FormulaTask {
    private static final TimeTypeTasker TASKER = new TimeTypeTasker("sleep", TimeTypeTasker.sleep(1000));

    @Scheduled(cron = "0 5/15 * * * *")
    public void every15Minute() {
        TASKER.addDateTime(LocalDateTime.now(), TimeTypeTasker.usedSet());
        TASKER.start();
    }

    public static void main(String[] args) throws InterruptedException {
        TASKER.addDateTime(LocalDateTime.now(), TimeTypeTasker.usedSet());
        TASKER.clear();
        var start = LocalDateTime.of(2020, 1, 1, 23, 0);
        var end = start.plusHours(1);
        for (var curr = start; curr.isBefore(end); curr = curr.plusMinutes(15)) {
            TASKER.addDateTime(curr, TimeTypeTasker.usedSet());
        }
        System.out.println(TASKER.getCalcTime());
        TASKER.start();
        Thread.sleep(1000);
    }
}
