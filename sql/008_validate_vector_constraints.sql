BEGIN;
DO $$
BEGIN
    INSERT INTO public.documents(document_id,title,content)
    VALUES ('p93-validation-doc','validation','validation');
    INSERT INTO public.chunks(chunk_id,document_id,chunk_index,content,word_count)
    VALUES ('p93-validation-chunk','p93-validation-doc',0,'validation',1);
    INSERT INTO public.embedding_models(model_id,provider,dimensions,normalized)
    VALUES ('p93-validation-model','synthetic',3,true);
    BEGIN
        INSERT INTO public.embeddings(chunk_id,model_id,dimensions,embedding)
        VALUES ('p93-validation-chunk','p93-validation-model',3,'[1,0]'::vector);
        RAISE EXCEPTION 'expected vector dimension check';
    EXCEPTION WHEN check_violation THEN
        RAISE NOTICE 'PASS: vector dimensions';
    END;
    BEGIN
        INSERT INTO public.embeddings(chunk_id,model_id,dimensions,embedding)
        VALUES ('p93-validation-chunk','p93-validation-model',2,'[1,0]'::vector);
        RAISE EXCEPTION 'expected model dimension FK';
    EXCEPTION WHEN foreign_key_violation THEN
        RAISE NOTICE 'PASS: model dimensions FK';
    END;
    BEGIN
        INSERT INTO public.embeddings(chunk_id,model_id,dimensions,embedding)
        VALUES ('p93-validation-chunk','p93-validation-model',3,'[0,0,0]'::vector);
        RAISE EXCEPTION 'expected nonzero check';
    EXCEPTION WHEN check_violation THEN
        RAISE NOTICE 'PASS: nonzero vector';
    END;
    INSERT INTO public.embeddings(chunk_id,model_id,dimensions,embedding)
    VALUES ('p93-validation-chunk','p93-validation-model',3,'[1,0,0]'::vector);
    BEGIN
        INSERT INTO public.embeddings(chunk_id,model_id,dimensions,embedding)
        VALUES ('p93-validation-chunk','p93-validation-model',3,'[1,0,0]'::vector);
        RAISE EXCEPTION 'expected embedding uniqueness';
    EXCEPTION WHEN unique_violation THEN
        RAISE NOTICE 'PASS: embedding primary key';
    END;
END $$;
ROLLBACK;
