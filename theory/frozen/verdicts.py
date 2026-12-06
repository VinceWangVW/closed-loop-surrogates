"""Three-valued combinators for explicitly missing registered comparisons."""
def threshold(values, required, total=None):
    values=list(values);total=len(values) if total is None else total
    if total<len(values):raise ValueError('Roster smaller than comparison')
    lower=sum(v is True for v in values);upper=lower+total-sum(v is not None for v in values)
    return {'required':required,'total':total,'known':sum(v is not None for v in values),'lower':lower,'upper':upper,
       'met':True if lower>=required else False if upper<required else None}
def joint(*values):
    return False if any(v is False for v in values) else True if all(v is True for v in values) else None
