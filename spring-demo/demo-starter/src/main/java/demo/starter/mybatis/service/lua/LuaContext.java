package demo.starter.mybatis.service.lua;

import demo.starter.mybatis.entity.DefineFormula;
import demo.starter.mybatis.entity.DefineFormulaArg;
import lombok.Getter;
import lombok.Setter;

import java.util.HashSet;
import java.util.Set;

/**
 * @author bin
 * @since 2026/12/20
 */
@Getter
@Setter
public final class LuaContext {
    public final DefineFormula formula;
    public final DefineFormulaArg formulaArg;
    public final LuaCache cache;
    public final Set<String> inKeys = new HashSet<>();
    public final StringBuilder sb = new StringBuilder();
    private volatile boolean running = true;

    public LuaContext(DefineFormula formula, DefineFormulaArg formulaArg, LuaCache cache) {
        this.formula = formula;
        this.formulaArg = formulaArg;
        this.cache = cache;
        sb.append("\n").append(formula.getId()).append("-").append(formulaArg.getOutKey()).append(":\n");
    }

}
