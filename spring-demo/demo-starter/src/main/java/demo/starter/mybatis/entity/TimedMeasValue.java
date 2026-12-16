package demo.starter.mybatis.entity;

import lombok.Getter;
import lombok.Setter;

import java.math.BigDecimal;
import java.time.LocalDateTime;

/**
 * @author bin
 * @since 2026/12/16
 */
@Getter
@Setter
public class TimedMeasValue {
    private LocalDateTime time;
    private String id;
    private BigDecimal value;
    private Integer quality;
}
