package demo.starter.mybatis.service.lua;

import demo.core.enums.TimeType;
import jakarta.annotation.Nonnull;
import lombok.Getter;
import lombok.Setter;

import java.time.LocalDateTime;
import java.util.Set;

/**
 * @author bin
 * @since 2026/12/25
 */
@Setter
@Getter
public class LuaFormulaParam {
    @Nonnull
    private LocalDateTime time;
    @Nonnull
    private TimeType timeType;
    private Set<Long> skipFormulaIds;
    private boolean saveData;
}
