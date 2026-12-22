package demo.starter.mybatis.service.lua;

import lombok.Getter;
import lombok.RequiredArgsConstructor;

import java.util.concurrent.ConcurrentHashMap;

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
