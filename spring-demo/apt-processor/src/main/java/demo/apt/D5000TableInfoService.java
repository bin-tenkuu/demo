package demo.apt;

import com.google.auto.service.AutoService;
import com.squareup.javapoet.*;

import javax.annotation.processing.*;
import javax.lang.model.SourceVersion;
import javax.lang.model.element.*;
import javax.lang.model.util.ElementFilter;
import javax.lang.model.util.Elements;
import javax.tools.Diagnostic;
import java.io.IOException;
import java.util.Collections;
import java.util.HashSet;
import java.util.Set;

/**
 * @author bin
 * @since 2026/09/29
 */
@AutoService(Processor.class)
public class D5000TableInfoService extends AbstractProcessor {
    private static final String classSuf = "Table";
    private static final Modifier[] defaultModifiers = {Modifier.PUBLIC, Modifier.STATIC, Modifier.FINAL};

    private Messager messager;
    private Filer filer;
    private Elements elementUtils;

    private final Set<TypeElement> set = new HashSet<>();

    @Override
    public synchronized void init(ProcessingEnvironment processingEnv) {
        super.init(processingEnv);
        this.messager = processingEnv.getMessager();
        this.filer = processingEnv.getFiler();
        this.elementUtils = processingEnv.getElementUtils();
    }

    @Override
    public Set<String> getSupportedAnnotationTypes() {
        return Collections.singleton(D5000.class.getCanonicalName());
    }

    @Override
    public Set<String> getSupportedOptions() {
        return new HashSet<>();
    }

    @Override
    public SourceVersion getSupportedSourceVersion() {
        return SourceVersion.latestSupported();
    }

    @Override
    public boolean process(Set<? extends TypeElement> annotations, RoundEnvironment roundEnv) {
        // 遍历所有被 @D5000 标记的元素
        for (Element element : roundEnv.getElementsAnnotatedWith(D5000.class)) {
            process(element);
        }
        return true; // 声明已处理该注解，其他处理器不再处理
    }

    private void process(Element element) {
        switch (element.getKind()) {
            case CLASS:
                process((TypeElement) element);
                break;
            case PACKAGE:
                PackageElement packageElement = (PackageElement) element;
                for (Element enclosedElement : packageElement.getEnclosedElements()) {
                    process(enclosedElement);
                }
                break;
        }
    }

    private void process(TypeElement element) {
        if (!set.add(element)) {
            return;
        }
        D5000 tableInfo = element.getAnnotation(D5000.class);
        if (tableInfo == null) {
            return;
        }
        ClassName className = ClassName.get(element);
        String packageName = elementUtils.getPackageOf(element).getQualifiedName().toString();
        ClassName innerClassName = ClassName.get(packageName, element.getSimpleName() + classSuf);
        TypeSpec.Builder innerClass = TypeSpec.classBuilder(innerClassName)
                .addSuperinterface(typeOf(TableInfo.class, className))
                .addModifiers(Modifier.PUBLIC, Modifier.FINAL)
                .addJavadoc("""
                        自动生成，请勿手动修改
                        @see $T
                        """, D5000TableInfoService.class);
        innerClass.addField(FieldSpec.builder(innerClassName, "INSTANCE")
                .addModifiers(defaultModifiers)
                .initializer("new $T()", innerClassName)
                .build());
        innerClass.addMethod(MethodSpec.constructorBuilder()
                .addModifiers(Modifier.PRIVATE)
                .build());
        innerClass.addField(FieldSpec.builder(typeOf(Class.class, className), "tableClass")
                .addModifiers(defaultModifiers)
                .initializer("$T.class", element)
                .build());
        innerClass.addField(FieldSpec.builder(short.class, "tableNo")
                .addModifiers(defaultModifiers)
                .initializer("$L", tableInfo.no())
                .build());
        innerClass.addField(FieldSpec.builder(String.class, "tableName")
                .addModifiers(defaultModifiers)
                .initializer("$S", tableInfo.name())
                .build());
        innerClass.addField(FieldSpec.builder(String.class, "tableNameChn")
                .addModifiers(defaultModifiers)
                .initializer("$S", tableInfo.nameChn())
                .build());
        innerClass.addField(FieldSpec.builder(Table.class, "table")
                .addModifiers(defaultModifiers)
                .initializer("new $T(tableNo, tableName, tableNameChn)", Table.class)
                .build());
        for (VariableElement field : ElementFilter.fieldsIn(element.getEnclosedElements())) {
            D5000 columnInfo = field.getAnnotation(D5000.class);
            if (columnInfo == null) {
                continue;
            }
            innerClass.addField(FieldSpec.builder(Column.class, columnInfo.name())
                    .addModifiers(defaultModifiers)
                    .initializer("new Column(table, $L, $S, $S)",
                            columnInfo.no(), columnInfo.name(), columnInfo.nameChn())
                    .addJavadoc("@see $T#$L", element, field.getSimpleName())
                    .build());
        }
        innerClass.addMethod(MethodSpec.methodBuilder("type")
                .addModifiers(Modifier.PUBLIC)
                .addAnnotation(Override.class)
                .returns(typeOf(Class.class, className))
                .addStatement("return tableClass")
                .build());
        innerClass.addMethod(MethodSpec.methodBuilder("no")
                .addModifiers(Modifier.PUBLIC)
                .addAnnotation(Override.class)
                .returns(short.class)
                .addStatement("return tableNo")
                .build());
        innerClass.addMethod(MethodSpec.methodBuilder("name")
                .addModifiers(Modifier.PUBLIC)
                .addAnnotation(Override.class)
                .returns(String.class)
                .addStatement("return tableName")
                .build());
        innerClass.addMethod(MethodSpec.methodBuilder("nameChn")
                .addModifiers(Modifier.PUBLIC)
                .addAnnotation(Override.class)
                .returns(String.class)
                .addStatement("return tableNameChn")
                .build());
        innerClass.addMethod(MethodSpec.methodBuilder("table")
                .addModifiers(Modifier.PUBLIC)
                .addAnnotation(Override.class)
                .returns(Table.class)
                .addStatement("return table")
                .build());
        innerClass.addMethod(MethodSpec.methodBuilder("create")
                .addModifiers(Modifier.PUBLIC)
                .addAnnotation(Override.class)
                .returns(className)
                .addStatement("return new $T()", className)
                .build());
        // 构建 Java 文件并写入
        JavaFile.Builder javaFile = JavaFile.builder(packageName, innerClass.build());
        try {
            JavaFile file = javaFile.build();
            // file.writeTo(System.out);
            file.writeTo(filer);
        } catch (IOException e) {
            messager.printMessage(Diagnostic.Kind.ERROR,
                    "生成代码失败: " + e.getMessage());
        }
    }

    private static TypeName typeOf(Class<?> baseType, TypeName paramName) {
        return ParameterizedTypeName.get(ClassName.get(baseType), paramName);
    }
}
