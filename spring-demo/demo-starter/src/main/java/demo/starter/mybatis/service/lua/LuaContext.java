package demo.starter.mybatis.service.lua;

import demo.starter.mybatis.entity.DefineFormula;
import demo.starter.mybatis.entity.DefineFormulaArg;
import demo.starter.mybatis.service.FormulaService;
import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import party.iroiro.luajava.Lua;
import party.iroiro.luajava.LuaException;
import party.iroiro.luajava.value.LuaValue;

import java.util.HashSet;
import java.util.Set;

/**
 * @author bin
 * @since 2026/12/20
 */
@Slf4j
public final class LuaContext {
    public final DefineFormula formula;
    public final DefineFormulaArg formulaArg;
    public final LuaCache cache;
    public final Set<String> inKeys = new HashSet<>();
    public final StringBuilder sb = new StringBuilder();
    @Getter
    private volatile boolean running = true;

    public LuaContext(DefineFormula formula, DefineFormulaArg formulaArg, LuaCache cache) {
        this.formula = formula;
        this.formulaArg = formulaArg;
        this.cache = cache;
        sb.append("\n").append(formula.getId()).append("-").append(formulaArg.getOutKey()).append(":\n");
    }

    @Override
    public int hashCode() {
        return Long.hashCode(formulaArg.getId());
    }

    @Override
    public boolean equals(Object obj) {
        return obj instanceof LuaContext o && formulaArg.getId().equals(o.formulaArg.getId());
    }

    public void setResult(boolean result) {
        running = result;
        cache.putResult(formulaArg.getId(), result);
    }

    public LuaValue[] run(Lua L) {
        try {
            FormulaService.loadLuaFn(L, formula);
            return L.get().call();
        } catch (LuaException e) {
            setResult(false);
            sb.append("lua脚本运行出错：\n").append(e.getMessage()).append("\n");
            log.warn("lua脚本运行出错", e);
            throw new RuntimeException("lua脚本运行出错", e);
        }
    }
}
