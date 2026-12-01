import torch
import torch.nn as nn
import torch.nn.functional as F

class FrozenBatchNorm2d(nn.Module):  # замороженная нормализация (параметры масштаба и сдвига не меняются)
    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.register_buffer("weight", torch.ones(num_features)) #регистрируем как буфер, а не как обучаемый параметр
        self.register_buffer("bias", torch.zeros(num_features)) #для каждого канала берем свои веса и баесы
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features) - eps)
        self.register_buffer("num_batches_tracked", None)

    def forward(self, x):
        if x.requires_grad: #если вычислительный граф есть, то если посчитаем через batch norm
        # то градиенты от weight и bias тоже сохранятся в вычислительном графе, но тк в нашем случае
        # батч норм замороженный, то градиенты весов и баеса сохранять не нужно, поэтому считаем вручную
            scale = self.weight * (self.running_var + self.eps).rsqrt()
            bias = self.bias - self.running_mean * scale
            scale = scale.reshape(1, -1, 1, 1)
            bias = bias.reshape(1, -1, 1, 1)
            out_dtype = x.dtype
            return scale.to(out_dtype) * x + bias.to(out_dtype)
        else:
            return F.batch_norm(
                x, self.running_mean,
                self.running_var,
                self.weight, self.bias,
                training=False, eps=self.eps
            )

    def _load_from_state_dict(self, state_dict,       # загрузка из словаря, который хранит значения
                              prefix, local_metadata, # параметров и буферов модели
                              strict, missing_keys, 
                              unexpected_keys, error_msgs):
        return super()._load_from_state_dict(state_dict, prefix,
                                            local_metadata,
                                            strict, missing_keys,
                                            unexpected_keys, error_msgs)


    def __repr__(self): # переобпределяем метод отображения результата print в консоль
        return f"FrozenBatchNorm2d(num_features={self.num_features}, eps={self.eps})"
    @classmethod
    def convert_frozen_batchnorm(cls, module): #конвертируем в frozen batch norm внутри уже созданной модели
        # module - нейросеть или отдельный слой, который мы хотим преобразовать
        bn_module = nn.modules.batchnorm
        # создаем переменную для того, чтобы сравнивать переданный слой одним из типов
        bn_module = (bn_module.BatchNorm2d, bn_module.SyncBatchNorm)
        res = module

        if isinstance(module, bn_module):
            res = cls(module.num_features) #если true, то создаем экземпляр класса FrozenBatchNorm
            if module.affine: # есть ли обучаемые параметры масштабирование (weight) и сдвиг (bias)
                with torch.no_grad():
                    res.weight.copy(module.weight) #копируем веса и баес с исходного слоя
                    res.bias.copy(module.bias) 
                res.running_mean.data = module.running_mean.data #переносим все остальное
                res.running_var.data = module.running_var.data
                res.eps = module.eps
                res.num_batches_tracked = module.num_batches_tracked

        else: #объект не является экземпляром BatchNorm или SyncBatchNorm, смотрим, что внури него
            for name, child in module.named_children(): # получаем дочерние модули с их именами
                # пример: в resnet модули: 'conv', 'batchnorm' и тд
                new_child = cls.convert_frozen_batchnorm(child) 
                #рекурсия: вызываем тот же самый метод, но уже для дочернего слоя
                if new_child is not child: 
                # если на предыдущем шаге произошла замена на FrozenBatchNorm, то результат true
                # если замены не было, например, если дочерний модуль conv, то false
                    res.add_module(name, new_child)

        return res

    @classmethod
    def convert_frozenbatchnorm2d_to_batchnorm2d(cls, module):
        res = module

        if isinstance(module, FrozenBatchNorm2d):
            res = nn.BatchNorm2d(module.num_features, module.eps)

            res.weight.data = module.weight.data.clone().detach()
            res.bias.data = module.bias.data.clone().detach()
            res.running_mean.data = module.running_mean.data.clone().detach()
            res.running_var.data = module.running_var.data.clone().detach()
            res.eps = module.eps
            res.num_batches_tracked = module.num_batches_tracked

        else:
            for name, child in module.named_children():
                new_child = cls.convert_frozenbatchnorm2d_to_batchnorm2d(child)
                if new_child is not child:
                    res.add_module(name, new_child)

        return res

