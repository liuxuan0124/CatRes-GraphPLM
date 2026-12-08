#!usr/bin/perl -w
############################################################################
#由输入的标准化后的@WOP计算@JSD数组并返回
############################################################################
package JSD;
BEGIN{}

sub JSD
{
	my(@WOP)=@_;
	
	my $chain_len=scalar(@WOP);
	my @residue_back=(0.078,0.051,0.041,0.052,0.024,0.034,0.059,0.083,0.025,0.062,0.092,0.056,0.024,0.044,0.043,0.059,0.055,0.014,0.034,0.072);
	my $i=0;
	my $j=0;
	my @JSD=();
	
	for($i=0;$i<$chain_len;$i++)
	{
		for($j=0;$j<20;$j++)
		{
			if($WOP[$i][$j]>0)
			{
				$JSD[$i]+=$WOP[$i][$j]*log($WOP[$i][$j]/(0.5*$WOP[$i][$j]+0.5*$residue_back[$j]));
			}
			$JSD[$i]+=$residue_back[$j]*log($residue_back[$j]/(0.5*$WOP[$i][$j]+0.5*$residue_back[$j]));
		}
	}
	
	return(@JSD);
}
return 1;
END{}