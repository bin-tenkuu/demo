package demo.starter.mybatis.service.lua;

import com.fasterxml.jackson.annotation.JsonIgnore;
import demo.starter.mybatis.entity.DefineFormula;
import lombok.Getter;
import party.iroiro.luajava.Lua;

import java.nio.ByteBuffer;
import java.util.concurrent.ConcurrentHashMap;

/**
 * @author bin
 * @since 2026/12/20
 */
@Getter
public final class LuaCache {
    public final ConcurrentHashMap<String, Double> valueCache = new ConcurrentHashMap<>();
    public final ConcurrentHashMap<Long, Boolean> resultCache = new ConcurrentHashMap<>();
    public final StringBuilder log = new StringBuilder();
    /// formula -> fn字节码缓存
    @JsonIgnore
    private transient final ConcurrentHashMap<Long, byte[]> fnCache = new ConcurrentHashMap<>();

    public void putValue(String key, Double value) {
        valueCache.put(key, value);
    }

    public Double getValue(String key) {
        return valueCache.get(key);
    }

    public void putResult(Long key, Boolean result) {
        resultCache.put(key, result);
    }

    public void loadLuaFn(Lua L, DefineFormula formula) {
        var formulaId = formula.getId();
        var bytes = fnCache.get(formulaId);
        if (bytes == null) {
            L.load(formula.getLuaScript());
            var byteBuffer = L.dump();
            if (byteBuffer == null) {
                return;
            }
            var dup = byteBuffer.duplicate();
            bytes = new byte[dup.remaining()];
            dup.get(bytes);
            fnCache.putIfAbsent(formulaId, bytes);
        } else {
            var buffer = ByteBuffer.allocateDirect(bytes.length);
            buffer.put(bytes).flip();
            L.load(buffer, "formula-" + formulaId);
        }
    }
}
