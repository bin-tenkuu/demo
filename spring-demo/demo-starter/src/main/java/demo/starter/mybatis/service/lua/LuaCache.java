package demo.starter.mybatis.service.lua;

import com.fasterxml.jackson.annotation.JsonIgnore;
import lombok.Getter;
import lombok.RequiredArgsConstructor;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Future;

/**
 * @author bin
 * @since 2026/12/20
 */
@Getter
@RequiredArgsConstructor
public final class LuaCache {
    public final boolean saveData;
    public final ConcurrentHashMap<String, Double> valueCache = new ConcurrentHashMap<>();
    public final ConcurrentHashMap<Long, Boolean> resultCache = new ConcurrentHashMap<>();
    public final StringBuilder log = new StringBuilder();
    @JsonIgnore
    public transient final List<Future<?>> waitList = new ArrayList<>();

    public void putValue(String key, Double value) {
        valueCache.put(key, value);
    }

    public Double getValue(String key) {
        return valueCache.get(key);
    }

    public void putResult(Long key, Boolean result) {
        resultCache.put(key, result);
    }

}
